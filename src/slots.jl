# Client identity and slot management.
#
# FlootyHub owns the model context; this layer decides which logical sequence
# a caller uses and keeps a fair queue when several clients ask at once.
# Payload/protocol concerns stay in FlootyStreams.

mutable struct ClientSlot
    id::String
    seq_id::Int
    active::Bool
    requests::Int
    last_used::Float64
end

mutable struct SlotManager
    lock::ReentrantLock
    requested::String
    mode::Ref{String}
    max_sequences::Ref{Int}
    clients::Dict{String,ClientSlot}
    queue::Vector{String}
    warning::Ref{String}
end

SlotManager() = SlotManager(ReentrantLock(), "auto", Ref("logical"), Ref(1),
                            Dict{String,ClientSlot}(), String[], Ref(""))

const SLOT_MANAGER = SlotManager()

function _free_memory_gb()
    if Sys.islinux() && isfile("/proc/meminfo")
        for line in readlines("/proc/meminfo")
            startswith(line, "MemAvailable:") || continue
            parts = split(line)
            length(parts) >= 2 || break
            return parse(Float64, parts[2]) / 1024 / 1024
        end
    end
    return Sys.free_memory() / 1024^3
end

"Choose a slot mode using the memory actually available to the host."
function resolve_slot_mode(; requested::AbstractString = get(ENV, "FLOOTY_SLOT_MODE", "auto"),
                           max_sequences::Int = 1)
    requested = lowercase(strip(String(requested)))
    isempty(requested) && (requested = "auto")
    logical_gb = something(tryparse(Float64, get(ENV, "FLOOTY_SLOT_LOGICAL_MIN_GB", "8")), 8.0)
    parallel_gb = something(tryparse(Float64, get(ENV, "FLOOTY_SLOT_PARALLEL_MIN_GB", "24")), 24.0)
    free = _free_memory_gb()
    warning = ""

    if requested == "auto"
        mode = free >= parallel_gb ? "parallel" :
               free >= logical_gb ? "isolated" : "logical"
    elseif requested in ("logical", "isolated", "parallel")
        mode = requested
    else
        mode = "logical"
        warning = "unknown slot mode '$requested'; using logical"
    end

    # True parallel decode needs a separate context per client. Until those are
    # available, isolated KV sequences are the safe memory-aware fallback.
    if mode == "parallel"
        warning = "parallel decode needs per-client contexts; using isolated KV sequences"
        mode = "isolated"
    end
    allow_isolated = lowercase(strip(get(ENV, "FLOOTY_SLOT_ISOLATED", "0"))) in
                     ("1", "true", "on")
    if mode == "isolated" && !allow_isolated
        warning = "isolated KV sequences are experimental; using logical " *
                  "(set FLOOTY_SLOT_ISOLATED=1 to opt in)"
        mode = "logical"
    end
    if mode == "isolated" && max_sequences < 2
        warning = isempty(warning) ?
            "model np=1 cannot isolate KV sequences; using logical" : warning
        mode = "logical"
    end
    return mode, warning, free
end

function configure_slots!(manager::SlotManager=SLOT_MANAGER; max_sequences::Int = 1)
    manager.requested = lowercase(strip(String(get(ENV, "FLOOTY_SLOT_MODE", "auto"))))
    isempty(manager.requested) && (manager.requested = "auto")
    manager.max_sequences[] = max(1, max_sequences)
    mode, warning, free = resolve_slot_mode(; requested = manager.requested,
                                             max_sequences = max_sequences)
    manager.mode[] = mode
    manager.warning[] = warning
    if !isempty(warning)
        @warn "[FlootyHub] slot mode" requested = manager.requested effective = mode warning = warning free_gib = round(free; digits = 1)
    end
    return mode
end

"Attach a request to a client slot. Returns identity/sequence/queue metadata."
function acquire_slot!(manager::SlotManager=SLOT_MANAGER, client_id=nothing)
    id = client_id === nothing || isempty(String(client_id)) ? "anonymous" : String(client_id)
    return lock(manager.lock) do
        slot = get(manager.clients, id, nothing)
        if slot === nothing
            n = manager.max_sequences[]
            used = Set{Int}(s.seq_id for s in values(manager.clients))
            free = findfirst(i -> !(i in used), 1:n)
            seq = free === nothing ? 1 + (hash(id) % n) : free
            slot = ClientSlot(id, seq, false, 0, time())
            manager.clients[id] = slot
        end
        push!(manager.queue, id)
        slot.active = true
        slot.requests += 1
        slot.last_used = time()
        seq = manager.mode[] == "isolated" ? slot.seq_id : 0
        (
            client = id,
            slot = manager.mode[] == "isolated" ? string("seq-", slot.seq_id) : "shared",
            seq_id = seq,
            queue_depth = length(manager.queue) - 1,
            active_clients = count(s -> s.active, values(manager.clients)),
            slot_mode = manager.mode[],
        )
    end
end

function release_slot!(manager::SlotManager=SLOT_MANAGER, info=nothing)
    lock(manager.lock) do
        idx = findfirst(==(info.client), manager.queue)
        idx === nothing || deleteat!(manager.queue, idx)
        slot = get(manager.clients, info.client, nothing)
        slot === nothing || (slot.active = false)
    end
    refresh_slot_metrics!(manager)
    return nothing
end

"Snapshot for metrics/admin endpoints."
function slot_snapshot(manager::SlotManager=SLOT_MANAGER)
    return lock(manager.lock) do
        Dict{String,Any}(
            "mode" => manager.mode[],
            "requested_mode" => manager.requested,
            "warning" => manager.warning[],
            "max_sequences" => manager.max_sequences[],
            "queue_depth" => length(manager.queue),
            "active_clients" => count(s -> s.active, values(manager.clients)),
            "clients" => [Dict{String,Any}(
                "id" => s.id, "seq_id" => s.seq_id, "active" => s.active,
                "requests" => s.requests, "last_used" => s.last_used)
                for s in values(manager.clients)],
        )
    end
end
