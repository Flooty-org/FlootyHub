const _BACKEND_LOCK = ReentrantLock()
const _BACKEND_READY = Ref(false)

function ensure_backend!()
    lock(_BACKEND_LOCK) do
        if !_BACKEND_READY[]
            FlootyLlamaCpp.init_backend()
            _BACKEND_READY[] = true
        end
    end
    return nothing
end

mutable struct Engine
    name::String
    model::FlootyLlamaCpp.LLamaModel
    ctx::FlootyLlamaCpp.LLamaContext
    lock::ReentrantLock
    n_ctx::Int
    created_at::Float64
end

function Engine(entry::ModelEntry; n_ctx::Int = 0, n_gpu_layers::Int = 99,
                n_threads::Int = 4)
    path = model_path(entry)
    path === nothing && error("Model '$(entry.name)' is not installed. Run 'flootyhub pull $(entry.name)'.")
    ensure_backend!()
    model = FlootyLlamaCpp.load_model(path; n_gpu_layers = n_gpu_layers)
    train = Int(model.n_ctx_train)
    train > 0 || (train = 4096)
    budget = n_ctx > 0 ? n_ctx : min(4096, max(512, train))
    budget = max(1, min(budget, train))
    ctx = FlootyLlamaCpp.create_context(model; n_ctx = budget,
                                        n_batch = min(budget, 512),
                                        n_threads = n_threads)
    return Engine(entry.name, model, ctx, ReentrantLock(),
                  Int(ctx.n_ctx), time())
end

function close_engine!(engine::Engine)
    lock(engine.lock) do
        FlootyLlamaCpp.safe_free_context(engine.ctx)
        FlootyLlamaCpp.safe_free_model(engine.model)
    end
    return nothing
end

function engine_vocab_size(engine::Engine)
    vocab = FlootyLlamaCpp.LibLlama.llama_model_get_vocab(engine.model.ptr)
    return Int(FlootyLlamaCpp.LibLlama.llama_vocab_n_tokens(vocab))
end

function build_sampler(engine::Engine; temperature::Float64 = 0.8,
                       top_k::Int = 40, top_p::Float64 = 0.95,
                       min_p::Float64 = 0.05, repeat_penalty::Float64 = 1.1,
                       frequency_penalty::Float64 = 0.0,
                       presence_penalty::Float64 = 0.0,
                       seed::UInt32 = UInt32(0))
    if temperature <= 0.0
        return FlootyLlamaCpp.sampler_chain([FlootyLlamaCpp.sampler_greedy()])
    end
    parts = FlootyLlamaCpp.Sampler[]
    if repeat_penalty != 1.0 || frequency_penalty != 0.0 || presence_penalty != 0.0
        push!(parts, FlootyLlamaCpp.sampler_penalties(
            engine_vocab_size(engine);
            last_n = 64,
            repeat_penalty = Float32(repeat_penalty),
            frequency_penalty = Float32(frequency_penalty),
            presence_penalty = Float32(presence_penalty)))
    end
    top_k > 0 && push!(parts, FlootyLlamaCpp.sampler_top_k(top_k))
    if top_p > 0.0 && top_p < 1.0
        push!(parts, FlootyLlamaCpp.sampler_top_p(Float32(top_p)))
    end
    min_p > 0.0 && push!(parts, FlootyLlamaCpp.sampler_min_p(Float32(min_p)))
    push!(parts, FlootyLlamaCpp.sampler_temperature(Float32(temperature)))
    push!(parts, FlootyLlamaCpp.sampler_dist(UInt32(seed & 0xffffffff)))
    return FlootyLlamaCpp.sampler_chain(parts)
end



"""
    _chat_pairs(messages) :: Vector{Tuple{String,String}}

Julia-style type dispatch boundary: if `messages` is already a homogeneous
vector of (role, text) tuples, return it untouched (no boxing, no json_get
calls). Otherwise materialise a typed vector by extracting the fields once,
so the hot generation path never deals with `Any`-typed JSON values.
"""
function _chat_pairs(messages::AbstractVector{<:Tuple{<:AbstractString,<:AbstractString}})
    return messages
end
function _chat_pairs(messages::AbstractVector)
    n = length(messages)
    out = Vector{Tuple{String,String}}(undef, n)
    @inbounds for i in 1:n
        m = messages[i]
        role = as_string(json_get(m, :role, "user"))
        role == "developer" && (role = "system")
        content = json_get(m, :content, "")
        text = if content isa AbstractString
            String(content)
        elseif content === nothing
            ""
        else
            io = IOBuffer()
            for part in content
                t = as_string(json_get(part, :text, ""))
                isempty(t) || print(io, t)
            end
            String(take!(io))
        end
        out[i] = (role, text)
    end
    return out
end

function chat_prompt(engine::Engine, messages)
    chat_prompt(engine, _chat_pairs(messages))
end

function chat_prompt(engine::Engine, messages::AbstractVector{<:Tuple{<:AbstractString,<:AbstractString}})
    chat = FlootyLlamaCpp.ChatMessage[]
    for (role, text) in messages
        push!(chat, FlootyLlamaCpp.ChatMessage(String(role), String(text)))
    end

    try
        return FlootyLlamaCpp.apply_chat_template(engine.model, chat;
                                                  add_generation_prompt = true)
    catch
        io = IOBuffer()
        for m in chat
            if m.role == "system"
                println(io, m.content)
            elseif m.role == "assistant"
                println(io, "Assistant: ", m.content)
            elseif m.role == "tool"
                println(io, "Tool: ", m.content)
            else
                println(io, "User: ", m.content)
            end
        end
        print(io, "Assistant:")
        return String(take!(io))
    end
end

function generate_text(engine::Engine, prompt::AbstractString;
                       max_tokens::Int = 256,
                       temperature::Float64 = 0.8,
                       top_k::Int = 40, top_p::Float64 = 0.95,
                       min_p::Float64 = 0.05,
                       repeat_penalty::Float64 = 1.1,
                       frequency_penalty::Float64 = 0.0,
                       presence_penalty::Float64 = 0.0,
                       seed::UInt32 = UInt32(0),
                       stop::Vector{String} = String[],
                       on_token = nothing)
    prompt_tokens = length(FlootyLlamaCpp.tokenize(engine.model, String(prompt);
                                                   add_special=false, parse_special=true))
    available = engine.n_ctx - prompt_tokens - 4
    available > 0 || throw(ArgumentError(
        "prompt uses $(prompt_tokens) tokens but the model context is $(engine.n_ctx); " *
        "increase the server context or shorten the prompt"))
    n_predict = max(1, min(max_tokens, available))
    sampler = build_sampler(engine; temperature, top_k, top_p, min_p,
                            repeat_penalty, frequency_penalty, presence_penalty, seed)
    stops = filter(!isempty, stop)
    max_stop = isempty(stops) ? 0 : maximum(length, stops)
    pending = ""
    output = IOBuffer()
    eval_count = Ref(0)
    stop_hit = Ref(false)

    emit(text) = begin
        isempty(text) && return
        write(output, text)
        on_token === nothing || on_token(text)
    end

    function feed(piece)
        eval_count[] += 1
        pending *= piece
        if max_stop > 0
            hit = 0
            for s in stops
                r = findfirst(s, pending)
                r === nothing && continue
                (hit == 0 || first(r) < hit) && (hit = first(r))
            end
            if hit > 0
                hit > 1 && emit(pending[1:prevind(pending, hit)])
                pending = ""
                stop_hit[] = true
                return false
            end
            if length(pending) > max_stop
                keep = max_stop
                n = length(pending) - keep
                emit(first(pending, n))
                pending = last(pending, keep)
            end
        else
            emit(pending)
            pending = ""
        end
        return true
    end

    started = time_ns()
    try
        lock(engine.lock) do
            FlootyLlamaCpp.memory_clear!(engine.ctx)
            FlootyLlamaCpp.generate(engine.ctx, String(prompt);
                                    n_predict = n_predict,
                                    sampler = sampler,
                                    callback = feed,
                                    add_special = false,
                                    parse_special = true)
        end
    finally
        FlootyLlamaCpp.safe_free_sampler(sampler)
    end
    isempty(pending) || emit(pending)
    finish = stop_hit[] ? "stop" : (eval_count[] >= n_predict ? "length" : "stop")
    elapsed = time_ns() - started
    text = String(take!(output))
    return (
        text = text,
        prompt_tokens = prompt_tokens,
        eval_count = eval_count[],
        finish_reason = finish,
        duration_ns = elapsed,
    )
end

mutable struct ModelHost
    lock::ReentrantLock
    engine::Union{Engine,Nothing}
    n_ctx::Int
    n_gpu_layers::Int
    n_threads::Int
    loading::Ref{Bool}
    loading_name::Ref{String}
    last_used::Ref{Float64}
end

ModelHost(; n_ctx::Int = 0, n_gpu_layers::Int = 99, n_threads::Int = 4) =
    ModelHost(ReentrantLock(), nothing, n_ctx, n_gpu_layers, n_threads,
              Ref(false), Ref(""), Ref(0.0))

touch!(host::ModelHost) = (host.last_used[] = time(); nothing)

function host_engine!(host::ModelHost, name::AbstractString)
    name = strip_provider_prefix(String(name))
    # Fast path: already loaded.
    lock(host.lock) do
        if host.engine !== nothing && host.engine.name == name
            touch!(host)
            return host.engine
        end
    end
    entry = model_entry(name)
    entry === nothing && error("model '$(name)' not found")
    host.loading[] = true
    host.loading_name[] = name
    try
        lock(host.lock) do
            if host.engine !== nothing && host.engine.name == name
                touch!(host)
                return host.engine
            end
            host.engine === nothing || close_engine!(host.engine)
            host.engine = Engine(entry; n_ctx = host.n_ctx,
                                 n_gpu_layers = host.n_gpu_layers,
                                 n_threads = host.n_threads)
            touch!(host)
            return host.engine
        end
    finally
        host.loading[] = false
        host.loading_name[] = ""
    end
end

function unload_idle!(host::ModelHost, timeout::Real)
    timeout > 0 || return false
    return lock(host.lock) do
        host.engine === nothing && return false
        time() - host.last_used[] < timeout && return false
        name = host.engine.name
        close_engine!(host.engine)
        host.engine = nothing
        host.last_used[] = 0.0
        @info "unloaded idle model" model = name timeout = timeout
        return true
    end
end

function loaded_model_info(host::ModelHost; blocking::Bool = true)
    if !blocking
        trylock(host.lock) || return nothing
    else
        lock(host.lock)
    end
    info = try
        if host.engine === nothing
            nothing
        else
            e = host.engine
            entry = model_entry(e.name)
            (
                name = e.name,
                n_ctx = e.n_ctx,
                size = entry === nothing ? 0 : entry.size,
                created_at = e.created_at,
            )
        end
    finally
        unlock(host.lock)
    end
    return info
end
