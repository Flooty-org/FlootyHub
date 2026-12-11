function kv_cache_dir()
    paths = ensure_hub!()
    dir = joinpath(paths.cache, "kv")
    isdir(dir) || mkpath(dir)
    return dir
end

function kv_cache_key(entry::ModelEntry, n_ctx::Integer)
    identity = !isempty(entry.tree) ? entry.tree :
               (!isempty(entry.sha256) ? entry.sha256 : "$(entry.repo):$(entry.file)")
    material = "v2|$(identity)|$(Int(n_ctx))"
    return slugify(entry.name) * "-" * first(sha256_string(material), 32)
end

function kv_cache_path(key::AbstractString)
    return joinpath(kv_cache_dir(), String(key) * ".state")
end

function write_kv_cache_bytes!(key::AbstractString, data::AbstractVector{UInt8})
    path = kv_cache_path(key)
    tmp = path * ".tmp"
    open(tmp, "w") do io
        write(io, data)
    end
    mv(tmp, path; force = true)
    return path
end

function read_kv_cache_bytes(key::AbstractString)
    path = kv_cache_path(key)
    isfile(path) || return nothing
    return read(path)
end

function save_kv_cache!(ctx, key::AbstractString; name::AbstractString = "",
                          n_ctx::Integer = 0, tokens::Union{Nothing,Vector{Int32}} = nothing)
    isempty(key) && return false
    data = FlootyLlamaCpp.save_state(ctx)
    write_kv_cache_bytes!(key, data)
    # Persist the token stream alongside the state so a restarted engine knows
    # which prompt prefix the restored KV actually belongs to.
    tokens_path = kv_cache_path(key) * ".tokens"
    if tokens !== nothing && !isempty(tokens)
        tmp = tokens_path * ".tmp"
        open(tmp, "w") do io
            write(io, reinterpret(UInt8, Vector{Int32}(tokens)))
        end
        mv(tmp, tokens_path; force = true)
    else
        rm(tokens_path; force = true)
    end
    meta = Dict{String,Any}(
        "name" => String(name),
        "n_ctx" => Int(n_ctx),
        "bytes" => length(data),
        "saved_at" => now_rfc3339(),
    )
    open(kv_cache_path(key) * ".json", "w") do io
        write(io, JSON.json(meta))
    end
    return true
end

"List saved KV-cache slots. Pass a model name to filter."
function kv_cache_slots(; name::AbstractString = "")
    slots = Dict{String,Any}[]
    dir = kv_cache_dir()
    wanted = strip(String(name))
    for file in sort(readdir(dir))
        endswith(file, ".state.json") || continue
        meta = try
            JSON.parse(read(joinpath(dir, file), String); dicttype = Dict{String,Any})
        catch
            continue
        end
        slot_name = String(get(meta, "name", ""))
        (!isempty(wanted) && slot_name != wanted) && continue
        key = first(file, lastindex(file) - length(".state.json"))
        state = joinpath(dir, key * ".state")
        if !isfile(state)
            meta["ready"] = false
        else
            meta["ready"] = true
            meta["bytes"] = Int(get(meta, "bytes", 0))
            meta["modified_at"] = Dates.format(Dates.unix2datetime(mtime(state)), "yyyy-mm-ddTHH:MM:SS.sssZ")
        end
        meta["key"] = key
        push!(slots, meta)
    end
    return slots
end

"Token stream saved with a KV slot (empty when the slot predates token sidecars)."
function load_kv_tokens(key::AbstractString)
    isempty(key) && return Int32[]
    path = kv_cache_path(key) * ".tokens"
    isfile(path) || return Int32[]
    data = read(path)
    iseven(length(data)) || return Int32[]
    return reinterpret(Int32, data)
end

function load_kv_cache!(ctx, key::AbstractString)
    isempty(key) && return false
    data = read_kv_cache_bytes(key)
    data === nothing && return false
    try
        FlootyLlamaCpp.load_state!(ctx, data)
        return true
    catch
        return false
    end
end

function remove_kv_cache!(name::AbstractString)
    dir = kv_cache_dir()
    wanted = strip(String(name))
    prefix = isempty(wanted) ? "" : slugify(wanted) * "-"
    removed = 0
    for file in readdir(dir)
        (endswith(file, ".state") || endswith(file, ".state.json") ||
         endswith(file, ".state.tokens")) || continue
        (!isempty(prefix) && !startswith(file, prefix)) && continue
        try
            rm(joinpath(dir, file); force = true)
            removed += 1
        catch
        end
    end
    return removed
end
"Delete ONE saved KV slot by its exact key (state + metadata). Returns files removed."
function delete_kv_slot!(key::AbstractString)::Int
    k = strip(String(key))
    isempty(k) && return 0
    dir = kv_cache_dir()
    removed = 0
    for suffix in (".state", ".state.json")
        path = joinpath(dir, k * suffix)
        if isfile(path)
            try
                rm(path; force = true)
                removed += 1
            catch
            end
        end
    end
    return removed
end

"Clear saved KV slots. With no name, clears all slots."
function clear_kv_cache!(; name::AbstractString = "")::Int
    wanted = strip(String(name))
    isempty(wanted) && return remove_kv_cache!("")
    return remove_kv_cache!(wanted)
end
