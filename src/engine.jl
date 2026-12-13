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
    system::String
    cache_key::String
    cache_active::Bool
    reasoning_effort::String
    last_used::Float64
    decoded::Bool
end

function _tensor_override_pairs(raw::AbstractString)
    pairs = Pair{String,String}[]
    for item in split(String(raw), ','; keepempty = false)
        eq = findfirst('=', item)
        eq === nothing && continue
        pattern = strip(item[1:prevind(item, eq)])
        device = strip(item[nextind(item, eq):end])
        (isempty(pattern) || isempty(device)) && continue
        push!(pairs, pattern => device)
    end
    return pairs
end

function _ggml_type_from_string(raw::AbstractString)
    isempty(raw) && return nothing
    name = Symbol("GGML_TYPE_", uppercase(String(raw)))
    return isdefined(FlootyLlamaCpp.LibLlama, name) ?
           getfield(FlootyLlamaCpp.LibLlama, name) : nothing
end

function _flag_value(raw::AbstractString)
    s = lowercase(strip(String(raw)))
    return s == "on" || s == "true" || s == "1" ? true :
           (s == "off" || s == "false" || s == "0" ? false : nothing)
end

"""
    model_context_window(entry; n_ctx=0, train=0) -> Int

Effective context window after the configured `ctx` and the memory-safe ceiling
are applied. Used both by the engine and by /v1/models so clients see the same
number the server will actually honor.
"""
function model_context_window(entry::ModelEntry; n_ctx::Int = 0, train::Int = 0)
    defaults = merge(model_defaults(entry), engine_live_settings())
    configured = tryparse(Int, get(defaults, "ctx", ""))
    auto = configured !== nothing ? configured : 4096
    budget = n_ctx > 0 ? n_ctx : auto
    train > 0 && (budget = min(budget, train))
    return budget
end

"""
    model_max_tokens(entry; n_ctx=0) -> Int

Generation cap advertised to clients. Prefer the explicit `max_tokens` in the
model spec; otherwise derive a generous cap from the model's context window.
"""
function model_max_tokens(entry::ModelEntry; n_ctx::Int = 0)
    defaults = merge(model_defaults(entry), engine_live_settings())
    configured = tryparse(Int, get(defaults, "max_tokens", ""))
    configured !== nothing && return max(1, configured)
    ctx = n_ctx > 0 ? n_ctx : model_context_window(entry)
    return min(16384, max(1024, ctx ÷ 4))
end

function Engine(entry::ModelEntry; n_ctx::Int = 0, n_gpu_layers::Int = 99,
                n_threads::Int = 4, cache_enabled::Bool = true)
    path = model_path(entry)
    path === nothing && error("Model '$(entry.name)' is not installed. Run 'flootyhub pull $(entry.name)'.")
    ensure_backend!()
    defaults = merge(model_defaults(entry), engine_live_settings())
    ple = expand_home(String(get(defaults, "ple", "")))
    overrides = _tensor_override_pairs(get(defaults, "ot", ""))
    lazy_raw = String(get(defaults, "lzm", get(defaults, "lazy", "")))
    model = if isdefined(FlootyLlamaCpp, :_extra_shard_paths)
        FlootyLlamaCpp.load_model(path; n_gpu_layers = n_gpu_layers,
                                  ple = isempty(ple) ? nothing : ple,
                                  tensor_overrides = overrides,
                                  lazy_mode = isempty(lazy_raw) ? nothing : lazy_raw)
    else
        FlootyLlamaCpp.load_model(path; n_gpu_layers = n_gpu_layers)
    end
    (model.architecture == "dflash" || is_draft_model_name(entry.name)) &&
        error("model '$(entry.name)' is a dflash/dspark/dspine draft artifact; it must be paired with its target model, not run standalone")
    train = Int(model.n_ctx_train)
    train > 0 || (train = 4096)
    # Run at the model's own configured context (model.toml `ctx`), not a tiny
    # hardcoded default — capped to a memory-safe ceiling on small boxes.
    budget = model_context_window(entry; n_ctx, train)
    n_batch = something(tryparse(Int, get(defaults, "batch", "")), 512)
    n_ubatch = something(tryparse(Int, get(defaults, "ubatch", "")), 0)
    n_parallel = something(tryparse(Int, get(ENV, "FLOOTY_SLOT_SEQUENCES", "")),
                           tryparse(Int, get(defaults, "np", "")), 1)
    type_k = _ggml_type_from_string(String(get(defaults, "ctk", "")))
    type_v = _ggml_type_from_string(String(get(defaults, "ctv", "")))
    flash_attn = _flag_value(String(get(defaults, "fa", "")))
    ctx = FlootyLlamaCpp.create_context(model; n_ctx = budget,
                                        n_batch = max(1, n_batch),
                                        n_ubatch = max(0, n_ubatch),
                                        n_threads = n_threads,
                                        n_parallel = max(1, n_parallel),
                                        type_k = type_k, type_v = type_v,
                                        flash_attn = flash_attn)
    cache_key = cache_enabled ? kv_cache_key(entry, Int(ctx.n_ctx)) : ""
    cache_active = false
    if !isempty(cache_key)
        try
            cache_active = load_kv_cache!(ctx, cache_key)
            if cache_active && PREFIX_KV_ENABLED[]
                saved_tokens = load_kv_tokens(cache_key)
                if !isempty(saved_tokens)
                    _PREFIX_TOKENS[(UInt(ctx.ptr), 0)] = saved_tokens
                end
            end
        catch
            cache_active = false
        end
    end
    effort = lowercase(String(get(defaults, "reasoning_effort", "high")))
    effort in ("xhigh", "high", "low", "off") || (effort = "high")
    return Engine(entry.name, model, ctx, ReentrantLock(),
                  Int(ctx.n_ctx), time(), model_system(entry),
                  cache_key, cache_active, effort, time(), false)
end

function close_engine!(engine::Engine)
    lock(engine.lock) do
        if !isempty(engine.cache_key) && engine.cache_active
            try
                save_kv_cache!(engine.ctx, engine.cache_key; name = engine.name,
                               n_ctx = engine.n_ctx,
                               tokens = get(_PREFIX_TOKENS, (UInt(engine.ctx.ptr), 0), nothing))
            catch err
                @debug "could not save llama.cpp KV cache" model = engine.name exception = err
            end
        end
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

const TOOL_CALL_OPEN = "\u003c" * "tool_call" * "\u003e"
const TOOL_CALL_CLOSE = "\u003c/" * "tool_call" * "\u003e"

const METRICS_FILE = joinpath(homedir(), ".flooty", "metrics")

"""
Publish live generation metrics for the TUI. The Hub is single-threaded while
generating, so a file (updated atomically) is used instead of an HTTP endpoint.
"""
function publish_metrics(; active::Bool, model::AbstractString = "",
                         phase::AbstractString = "idle", prompt_tokens::Int = 0,
                         generated::Int = 0, elapsed::Float64 = 0.0,
                         decode_tps::Float64 = 0.0, prompt_tps::Float64 = 0.0,
                         start_ts::Float64 = 0.0,
                         client::AbstractString = "", slot::AbstractString = "",
                         slot_mode::AbstractString = "", seq_id::Integer = 0,
                         queue_depth::Integer = 0, active_clients::Integer = 0)
    mkpath(dirname(METRICS_FILE))
    tmp = METRICS_FILE * ".tmp"
    open(tmp, "w") do io
        println(io, "active=", active ? 1 : 0)
        println(io, "model=", model)
        println(io, "phase=", phase)
        println(io, "prompt_tokens=", prompt_tokens)
        println(io, "generated=", generated)
        println(io, "elapsed=", elapsed)
        println(io, "decode_tps=", decode_tps)
        println(io, "prompt_tps=", prompt_tps)
        println(io, "start_ts=", start_ts)
        println(io, "ts=", time())
        println(io, "client=", client)
        println(io, "slot=", slot)
        println(io, "slot_mode=", slot_mode)
        println(io, "seq_id=", seq_id)
        println(io, "queue_depth=", queue_depth)
        println(io, "active_clients=", active_clients)
    end
    mv(tmp, METRICS_FILE; force = true)
    return
end

"Update only the live slot counters in the metrics file, preserving generation stats."
function refresh_slot_metrics!(manager::SlotManager)
    isfile(METRICS_FILE) || return nothing
    lines = readlines(METRICS_FILE)
    active = count(s -> s.active, values(manager.clients))
    queue = length(manager.queue)
    found_active = found_queue = false
    for i in eachindex(lines)
        if startswith(lines[i], "active_clients=")
            lines[i] = "active_clients=" * string(active)
            found_active = true
        elseif startswith(lines[i], "queue_depth=")
            lines[i] = "queue_depth=" * string(queue)
            found_queue = true
        end
    end
    found_active || push!(lines, "active_clients=" * string(active))
    found_queue || push!(lines, "queue_depth=" * string(queue))
    tmp = METRICS_FILE * ".tmp"
    open(tmp, "w") do io
        for line in lines
            println(io, line)
        end
    end
    mv(tmp, METRICS_FILE; force = true)
    return nothing
end

struct ChatEntry
    role::String
    content::String
    thinking::String
    tool_calls::Vector{Any}
    tool_call_id::Union{String,Nothing}
end

# The reference Qwen4 tokenizer encodes message content with
# allow_special=false, so data text can never become control tokens. Our
# rendered prompt is tokenized as one string (parse_special=true), so defuse
# literal control-token spellings inside message content with a zero-width
# space after '<' — they then tokenize as ordinary text, like references.
const _SPECIAL_LITERALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>",
                           "<think>", "</think>")
function _escape_specials(text::AbstractString)
    out = String(text)
    zwsp = "\u200b"
    for lit in _SPECIAL_LITERALS
        occursin(lit, out) || continue
        out = replace(out, lit => "<" * zwsp * lit[2:end])
    end
    return out
end

function _content_string(content)
    content === nothing && return ""
    content isa AbstractString && return String(content)
    io = IOBuffer()
    if content isa AbstractVector
        for part in content
            if part isa AbstractString
                print(io, part)
            else
                print(io, as_string(json_get(part, :text, "")))
            end
        end
    else
        print(io, string(content))
    end
    return String(take!(io))
end

_chat_entries(messages::AbstractVector{<:Tuple{<:AbstractString,<:AbstractString}}) =
    [ChatEntry(String(r), String(t), "", Any[], nothing) for (r, t) in messages]

function _chat_entries(messages::AbstractVector)
    out = ChatEntry[]
    for m in messages
        role = as_string(json_get(m, :role, "user"))
        role == "developer" && (role = "system")
        content = _escape_specials(_content_string(json_get(m, :content, "")))
        thinking = _escape_specials(as_string(json_get(m, :thinking,
                                     json_get(m, :reasoning_content, ""))))
        raw_calls = json_get(m, :tool_calls, nothing)
        calls = raw_calls isa AbstractVector ? Any[c for c in raw_calls] : Any[]
        tcid = json_get(m, :tool_call_id, nothing)
        push!(out, ChatEntry(role, content, thinking, calls,
                             tcid === nothing ? nothing : as_string(tcid)))
    end
    return out
end

function _normalize_tool(tool)
    fn = json_get(tool, :function, tool)
    params = json_get(fn, :parameters, nothing)
    params isa AbstractVector || return tool
    props = Dict{String,Any}()
    required = String[]
    for p in params
        name = as_string(json_get(p, :name, ""))
        isempty(name) && continue
        entry = Dict{String,Any}("type" => as_string(json_get(p, :type, "string")))
        desc = as_string(json_get(p, :description, ""))
        isempty(desc) || (entry["description"] = desc)
        props[name] = entry
        json_get(p, :required, false) === true && push!(required, name)
    end
    schema = Dict{String,Any}("type" => "object", "properties" => props)
    isempty(required) || (schema["required"] = required)
    return Dict{String,Any}(
        "type" => "function",
        "function" => Dict{String,Any}(
            "name" => as_string(json_get(fn, :name, "")),
            "description" => as_string(json_get(fn, :description, "")),
            "parameters" => schema,
        ),
    )
end

function _render_tool_defs(io, tools)
    isempty(tools) && return
    print(io, "\n\n# Tools\n\nYou may call one or more functions to assist with ",
          "the user query.\n\nYou are provided with function signatures within ",
          "\u003ctools\u003e\u003c/tools\u003e XML tags:\n\u003ctools\u003e\n")
    for tool in tools
        print(io, JSON.json(_normalize_tool(tool)), "\n")
    end
    print(io, "\u003c/tools\u003e\n\nIf you choose to call a function, use exactly ",
          "this format:\n", TOOL_CALL_OPEN,
          "\n\u003cfunction={function-name}\u003e\n",
          "\u003cparameter={parameter-name}\u003e\n{parameter-value}\n",
          "\u003c/parameter\u003e\n\u003c/function\u003e\n", TOOL_CALL_CLOSE)
    return
end

function _render_tool_calls(io, calls)
    for call in calls
        fn = json_get(call, :function, call)
        name = as_string(json_get(fn, :name, ""))
        args = json_get(fn, :arguments, nothing)
        if args isa AbstractString
            args = try
                JSON.parse(args; dicttype = Dict{String,Any})
            catch
                Dict{String,Any}()
            end
        end
        print(io, TOOL_CALL_OPEN, "\n\u003cfunction=", name, "\u003e\n")
        if args isa AbstractDict
            for (k, v) in args
                print(io, "\u003cparameter=", k, "\u003e\n",
                      v isa AbstractString ? String(v) : JSON.json(v),
                      "\n\u003c/parameter\u003e\n")
            end
        end
        print(io, "\u003c/function\u003e\n", TOOL_CALL_CLOSE)
    end
    return
end

function _coerce_arg(value::AbstractString)
    text = strip(value)
    isempty(text) && return ""
    looks_structured = any(p -> startswith(text, p), ("{", "[", "\"")) ||
                       text in ("true", "false", "null") ||
                       occursin(r"^-?[0-9]", text)
    looks_structured || return value
    return try
        JSON.parse(text)
    catch
        value
    end
end

function _parse_tool_calls(text::AbstractString)
    # Payload parsing belongs to the protocol layer (FlootyStreams); this layer
    # only splits the raw channel blocks emitted by FlootyLlamaCpp.
    calls = Any[]
    pos = 1
    while true
        i = findnext(TOOL_CALL_OPEN, text, pos)
        i === nothing && break
        j = findnext(TOOL_CALL_CLOSE, text, last(i) + 1)
        j === nothing && break
        block = text[last(i) + 1:prevind(text, first(j))]
        call = FlootyStreams.parse_tool_block(block)
        call === nothing || push!(calls, call)
        pos = last(j) + 1
    end
    return calls
end

"""
Architecture-dispatched chat prompt rendering. The `qwen4exp` specialization
renders the format explicitly because llama.cpp's built-in template engine
falls back to plain ChatML for it, which omits the `Reasoning effort` system
line and the ` thinking` assistant prefill; the model then leaks its
chain-of-thought into the answer.
"""
# Full chat message for the template engine, preserving thinking/tool calls.
function _full_chat_message(e::ChatEntry, role::AbstractString, content::AbstractString)
    calls = NamedTuple[]
    for c in e.tool_calls
        fn = json_get(c, :function, c)
        push!(calls, (name = as_string(json_get(fn, :name, "")),
                      arguments = json_get(fn, :arguments, Dict{String,Any}()),
                      id = as_string(json_get(c, :id, ""))))
    end
    return FlootyLlamaCpp.ChatMessage(String(role), String(content), e.thinking,
                                     Any[calls...],
                                     e.tool_call_id === nothing ? "" : e.tool_call_id)
end

function _render_prompt(::Val{:qwen4exp}, engine::Engine,
                        entries::Vector{ChatEntry}, effort::AbstractString,
                        tools)
    # Delegate prompt rendering to llama.cpp's REAL template engine (through
    # FlootyLlamaCpp's shim) so the prompt MATCHES the parser that splits
    # reasoning/tool calls — otherwise the model's native channel tokens leak.
    # The shim hard-codes its template kwargs (and this architecture's template
    # does not force-close thinking), so `off` must use the explicit renderer
    # below, which emits an empty think block and starts in content state.
    if FlootyLlamaCpp._shim_available() && effort != "off"
        # The shim renders the real Jinja template, but its message struct has no
        # tool field. Put the tool definitions in the system message so the model
        # can see them; the shim's parser still handles its native tool output.
        toolbuf = IOBuffer()
        _render_tool_defs(toolbuf, tools)
        tool_text = String(take!(toolbuf))
        chat = FlootyLlamaCpp.ChatMessage[]
        inserted = false
        for e in entries
            role = e.role == "developer" ? "system" : e.role
            content = e.content
            if !inserted && role == "system" && !isempty(tool_text)
                content = string(content, tool_text)
                inserted = true
            end
            push!(chat, _full_chat_message(e, role, content))
        end
        if !inserted && !isempty(tool_text)
            pushfirst!(chat, FlootyLlamaCpp.ChatMessage("system", lstrip(tool_text)))
        end
        # Use the shim directly: on failure (e.g. bad_alloc under memory
        # pressure) fall through to the explicit renderer below instead of
        # silently degrading to llama.cpp's plain-ChatML builtin template.
        rendered = try
            FlootyLlamaCpp._shim_render(Ptr{Cvoid}(engine.model.ptr), chat;
                                        add_generation_prompt = true,
                                        enable_thinking = effort != "off")
        catch
            nothing
        end
        if rendered === nothing
            # Transient allocation failure under memory pressure: retry once
            # before degrading to the explicit renderer.
            rendered = try
                FlootyLlamaCpp._shim_render(Ptr{Cvoid}(engine.model.ptr), chat;
                                            add_generation_prompt = true,
                                            enable_thinking = effort != "off")
            catch
                nothing
            end
        end
        rendered === nothing || return rendered
    end
    io = IOBuffer()
    print(io, "\u003c|im_start|\u003esystem\nReasoning effort is set to ",
          effort, ".")
    _render_tool_defs(io, tools)
    print(io, "\u003c|im_end|\u003e\n")
    for e in entries
        role = e.role == "developer" ? "system" : e.role
        if role == "assistant"
            print(io, "\u003c|im_start|\u003eassistant\n",
                  FlootyLlamaCpp.REASONING_OPEN, e.thinking,
                  FlootyLlamaCpp.REASONING_CLOSE, e.content)
            _render_tool_calls(io, e.tool_calls)
            print(io, "\u003c|im_end|\u003e\n")
        elseif role == "tool"
            print(io, "\u003c|im_start|\u003etool\n", e.content,
                  "\n\u003c|im_end|\u003e\n")
        else
            print(io, "\u003c|im_start|\u003e", role, "\n", e.content,
                  "\u003c|im_end|\u003e\n")
        end
    end
    print(io, "\u003c|im_start|\u003eassistant\n", FlootyLlamaCpp.REASONING_OPEN)
    effort == "off" && print(io, FlootyLlamaCpp.REASONING_CLOSE)
    return String(take!(io))
end

function chat_prompt(engine::Engine, messages;
                     reasoning_effort = engine.reasoning_effort,
                     tools = nothing)
    entries = _chat_entries(messages)
    if !isempty(engine.system) && !any(e -> e.role == "system", entries)
        pushfirst!(entries, ChatEntry("system", engine.system, "", Any[], nothing))
    end
    effort = lowercase(String(reasoning_effort))
    effort in ("xhigh", "high", "low", "off") || (effort = "high")
    tool_list = tools === nothing ? Any[] :
                (tools isa AbstractVector ? Any[t for t in tools] : Any[])
    architecture = Symbol(engine.model.architecture)
    return _render_prompt(Val(architecture), engine, entries, effort, tool_list)
end

function _render_prompt(::Val, engine::Engine, entries::Vector{ChatEntry},
                        effort::AbstractString, tools)
    # Tool definitions must reach every model, not just the Qwen-specific
    # renderer. The model's own Jinja template still handles the message shape.
    toolbuf = IOBuffer()
    _render_tool_defs(toolbuf, tools)
    tool_text = String(take!(toolbuf))
    chat = FlootyLlamaCpp.ChatMessage[]
    inserted = false
    for e in entries
        content = e.content
        if !inserted && !isempty(tool_text) && e.role in ("system", "developer")
            content = string(content, tool_text)
            inserted = true
        end
        push!(chat, _full_chat_message(e, e.role, content))
    end
    if !inserted && !isempty(tool_text)
        pushfirst!(chat, FlootyLlamaCpp.ChatMessage("system", lstrip(tool_text)))
    end
    try
        return FlootyLlamaCpp.apply_chat_template(engine.model, chat;
                                                  add_generation_prompt = true,
                                                  enable_thinking = effort != "off")
    catch
        io = IOBuffer()
        for e in entries
            if e.role == "system"
                println(io, e.content)
            elseif e.role == "assistant"
                println(io, "Assistant: ", e.content)
            elseif e.role == "tool"
                println(io, "Tool: ", e.content)
            else
                println(io, "User: ", e.content)
            end
        end
        isempty(tool_text) || println(io, tool_text)
        print(io, "Assistant:")
        return String(take!(io))
    end
end

const PREFIX_KV_ENABLED = Ref(get(ENV, "FLOOTY_PREFIX_KV", "1") in ("1", "true", "yes"))

"Enable/disable prompt-prefix KV reuse at runtime (no model reload)."
function set_prefix_kv!(on::Bool)
    PREFIX_KV_ENABLED[] = Bool(on)
    return PREFIX_KV_ENABLED[]
end
const _PREFIX_LOCK = ReentrantLock()
# One live KV prefix per (context, sequence), so slot modes never mix clients.
const _PREFIX_TOKENS = Dict{Tuple{UInt,Int},Vector{Int32}}()
const _PREFIX_STATS = Dict{String,Int}("hits" => 0, "misses" => 0, "reused_tokens" => 0)

"""
    _prefix_slot_prepare!(engine, ptoks) -> (seq_id, n_past)

Reuse the live KV prefix in sequence 0 when the new prompt strictly EXTENDS the
cached token stream (prefill only the delta at position n_past — M-RoPE safe, no
trim). Otherwise clear and prefill from 0. Disabled: always clear, prefill from 0.
"""
function _prefix_slot_prepare!(engine::Engine, ptoks::Vector{Int32}; seq_id::Int = 0)
    if !PREFIX_KV_ENABLED[]
        seq_id == 0 && FlootyLlamaCpp.memory_clear!(engine.ctx)
        return (seq_id, 0)
    end
    return lock(_PREFIX_LOCK) do
        key = (UInt(engine.ctx.ptr), seq_id)
        stored = get(_PREFIX_TOKENS, key, Int32[])
        L = length(stored)
        if L > 0 && length(ptoks) >= L && @views stored[1:L] == ptoks[1:L]
            # Exact-length match after a fresh restore has no logits for the
            # sampler; treat it as a miss (clear + full prefill) instead.
            if length(ptoks) == L && seq_id == 0 && !engine.decoded
                _PREFIX_STATS["misses"] += 1
                FlootyLlamaCpp.memory_clear!(engine.ctx)
                return (seq_id, 0)
            end
            _PREFIX_STATS["hits"] += 1
            _PREFIX_STATS["reused_tokens"] += L
            return (seq_id, L)
        end
        _PREFIX_STATS["misses"] += 1
        # memory_clear! wipes every sequence; isolated slots must not erase
        # another client's KV. A full prefill overwrites positions 0..L-1.
        seq_id == 0 && FlootyLlamaCpp.memory_clear!(engine.ctx)
        return (seq_id, 0)
    end
end

function _prefix_slot_finish!(engine::Engine, seq::Int, ptoks::Vector{Int32}, gen_tokens;
                              seq_id::Int = 0)
    PREFIX_KV_ENABLED[] || return nothing
    lock(_PREFIX_LOCK) do
        _PREFIX_TOKENS[(UInt(engine.ctx.ptr), seq_id)] = vcat(ptoks, gen_tokens)
    end
    return nothing
end

"Snapshot of the prefix-KV cache: hit/miss counts, reused tokens, live prefix."
function prefix_cache_stats()
    lock(_PREFIX_LOCK) do
        slots = count(v -> !isempty(v), values(_PREFIX_TOKENS))
        return Dict{String,Any}(
            "enabled" => PREFIX_KV_ENABLED[],
            "hits" => _PREFIX_STATS["hits"],
            "misses" => _PREFIX_STATS["misses"],
            "reused_tokens" => _PREFIX_STATS["reused_tokens"],
            "slots" => slots,
        )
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
                       on_token = nothing,
                       on_thinking = nothing,
                       thinking_prefill::Bool = false,
                       chat_records::AbstractString = "",
                       parse_tool_calls::Bool = false,
                       should_stop = nothing,
                       deadline_seconds::Float64 = something(
                           tryparse(Float64, get(ENV, "FLOOTY_MAX_GENERATION_SECONDS", "")),
                           120.0),
                       prefill_seconds::Float64 = something(
                           tryparse(Float64, get(ENV, "FLOOTY_MAX_PREFILL_SECONDS", "")),
                           300.0),
                       client::AbstractString = "", slot::AbstractString = "",
                       slot_mode::AbstractString = "", seq_id::Int = 0,
                       queue_depth::Int = 0, active_clients::Int = 0)
    slot_meta = (client = client, slot = slot, slot_mode = slot_mode, seq_id = seq_id,
                 queue_depth = queue_depth, active_clients = active_clients)
    start_ts = time()
    started = time_ns()
    prompt_tokens = length(FlootyLlamaCpp.tokenize(engine.model, String(prompt);
                                                   add_special=false, parse_special=true))
    publish_metrics(; slot_meta..., active = true, model = engine.name,
                      phase = "prefill", prompt_tokens = prompt_tokens,
                      start_ts = start_ts)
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
    thinking_out = IOBuffer()
    eval_count = Ref(0)
    stop_hit = Ref(false)
    cancelled = Ref(false)
    # Prefill can legitimately take minutes for a large Pi context; the decode
    # deadline only starts once the first token arrives.
    deadline = start_ts + max(1.0, prefill_seconds)
    first_token = Ref(0.0)
    prefill_start = Ref(0.0)
    last_pub = Ref(0.0)

    function publish_progress()
        now = time()
        now - last_pub[] < 0.5 && return
        last_pub[] = now
        ft = first_token[]
        el = (time_ns() - started) / 1e9
        dec = ft > 0 ? eval_count[] / max(now - ft, 0.001) : 0.0
        ptps = ft > 0 && prefill_start[] > 0 ?
               prompt_tokens / max(ft - prefill_start[], 0.001) : 0.0
        publish_metrics(; slot_meta..., active = true, model = engine.name,
                          phase = ft > 0 ? "decode" : "prefill",
                          prompt_tokens = prompt_tokens, generated = eval_count[],
                          elapsed = el, decode_tps = dec, prompt_tps = ptps,
                          start_ts = start_ts)
    end

    function check_cancel()
        if time() > deadline || (should_stop !== nothing && should_stop())
            cancelled[] = true
            return false
        end
        return true
    end

    # Rolling deadline: any emitted token proves progress, so the idle timeout
    # is measured from the latest token rather than from the first one.
    function touch_deadline!()
        now = time()
        first_token[] == 0.0 && (first_token[] = now)
        deadline = max(deadline, now + max(1.0, deadline_seconds))
        return nothing
    end

    function emit_callback(f, text)
        f === nothing && return true
        try
            f(text)
            return true
        catch err
            # A dead SSE client must stop generation cleanly and be treated as
            # a cancellation so the prefix/KV save stores only the prompt.
            cancelled[] = true
            @debug "stream callback failed; treating as cancellation" exception = err
            return false
        end
    end

    emit_visible(text) = begin
        isempty(text) && return true
        touch_deadline!()
        check_cancel() || return false
        eval_count[] += 1
        publish_progress()
        write(output, text)
        emit_callback(on_token, text) || return false
        return true
    end

    emit_thinking(text) = begin
        isempty(text) && return true
        if occursin("<" * "function=", text)
            println(stderr, "[flootyhub] tool markup leaked into thinking: ", repr(first(text, 120))); flush(stderr)
        end
        touch_deadline!()
        check_cancel() || return false
        eval_count[] += 1
        publish_progress()
        write(thinking_out, text)
        emit_callback(on_thinking, text) || return false
        return true
    end

    tool_text = IOBuffer()
    tool_state = :normal
    tool_buf = ""

    # Bare function markup emitted as ordinary text (no <tool_call> special
    # token) must still become a tool call, otherwise it leaks into content
    # and the turn stops with nothing executed.
    FUNC_OPEN = "<" * "function="
    FUNC_CLOSE = "</" * "function>"

    function route_tools(text)
        touch_deadline!()
        check_cancel() || return false
        tool_buf *= text
        keep = max(length(TOOL_CALL_OPEN), length(TOOL_CALL_CLOSE),
                   length(FUNC_OPEN), length(FUNC_CLOSE)) - 1
        while !isempty(tool_buf)
            if tool_state === :normal
                i_open = findfirst(TOOL_CALL_OPEN, tool_buf)
                i_func = findfirst(FUNC_OPEN, tool_buf)
                if i_func !== nothing &&
                   (i_open === nothing || first(i_func) < first(i_open))
                    before = tool_buf[1:prevind(tool_buf, first(i_func))]
                    emit_visible(before) || return false
                    print(tool_text, TOOL_CALL_OPEN, FUNC_OPEN)
                    tool_buf = tool_buf[nextind(tool_buf, last(i_func)):end]
                    tool_state = :func
                elseif i_open !== nothing
                    before = tool_buf[1:prevind(tool_buf, first(i_open))]
                    emit_visible(before) || return false
                    print(tool_text, TOOL_CALL_OPEN)
                    tool_buf = tool_buf[nextind(tool_buf, last(i_open)):end]
                    tool_state = :inside
                else
                    n = length(tool_buf)
                    if n > keep
                        cut = prevind(tool_buf, n - keep + 1)
                        emit_visible(tool_buf[1:prevind(tool_buf, cut)]) || return false
                        tool_buf = tool_buf[cut:end]
                    end
                    return true
                end
            elseif tool_state === :func
                idx = findfirst(FUNC_CLOSE, tool_buf)
                if idx !== nothing
                    print(tool_text, tool_buf[1:last(idx)], TOOL_CALL_CLOSE)
                    tool_buf = tool_buf[nextind(tool_buf, last(idx)):end]
                    tool_state = :normal
                else
                    n = length(tool_buf)
                    if n > keep
                        cut = prevind(tool_buf, n - keep + 1)
                        print(tool_text, tool_buf[1:prevind(tool_buf, cut)])
                        tool_buf = tool_buf[cut:end]
                    end
                    return true
                end
            else
                idx = findfirst(TOOL_CALL_CLOSE, tool_buf)
                if idx !== nothing
                    print(tool_text, tool_buf[1:prevind(tool_buf, first(idx))], TOOL_CALL_CLOSE)
                    tool_buf = tool_buf[nextind(tool_buf, last(idx)):end]
                    tool_state = :normal
                else
                    n = length(tool_buf)
                    if n > keep
                        cut = prevind(tool_buf, n - keep + 1)
                        print(tool_text, tool_buf[1:prevind(tool_buf, cut)])
                        tool_buf = tool_buf[cut:end]
                    end
                    return true
                end
            end
        end
        return true
    end

    function emit(text)
        isempty(text) && return true
        check_cancel() || return false
        return parse_tool_calls ? route_tools(text) : emit_visible(text)
    end

    function feed(piece)
        check_cancel() || return false
        pending *= piece
        if max_stop > 0
            hit = 0
            for s in stops
                r = findfirst(s, pending)
                r === nothing && continue
                (hit == 0 || first(r) < hit) && (hit = first(r))
            end
            if hit > 0
                hit > 1 && (emit(pending[1:prevind(pending, hit)]) || return false)
                pending = ""
                stop_hit[] = true
                return false
            end
            if length(pending) > max_stop
                keep = max_stop
                n = length(pending) - keep
                emit(first(pending, n)) || return false
                pending = last(pending, keep)
            end
        else
            emit(pending) || return false
            pending = ""
        end
        return true
    end

    gen_tokens = Int32[]
    finish_ref = Ref("stop")
    prefix_ptoks = Int32[]
    slot_seq = 0
    try
        lock(engine.lock) do
            # Requests carry the full message history, so a cached KV state from
            # a different request would corrupt the model's context. Clear it.
            ptoks = FlootyLlamaCpp.tokenize(engine.model, String(prompt);
                                            add_special = false, parse_special = true)
            prefix_ptoks = ptoks
            slot_seq, slot_past = _prefix_slot_prepare!(engine, ptoks; seq_id = seq_id)
            prefill_start[] = time()
            FlootyLlamaCpp.generate(engine.ctx, String(prompt);
                                    n_predict = n_predict,
                                    sampler = sampler,
                                    callback = feed,
                                    on_thinking = emit_thinking,
                                    on_tool_call = parse_tool_calls ?
                                        (block -> begin
                                            touch_deadline!()
                                            print(tool_text, TOOL_CALL_OPEN,
                                                  block, TOOL_CALL_CLOSE)
                                        end) : nothing,
                                    thinking_prefill = thinking_prefill,
                                    chat_records = chat_records,
                                    seq_id = slot_seq, n_past = slot_past,
                                    token_sink = gen_tokens,
                                    finish_ref = finish_ref,
                                    # Deadline-aware once decoding (per-token
                                    # check catches a silent parser); during
                                    # prefill only client disconnect aborts, so
                                    # legitimately long prefills are not cut by
                                    # the decode deadline.
                                    cancel_check = () -> first_token[] > 0 ?
                                        check_cancel() :
                                        !(should_stop !== nothing && should_stop()),
                                    add_special = false,
                                    parse_special = true)
            engine.decoded = true
        end
    finally
        FlootyLlamaCpp.safe_free_sampler(sampler)
        # Always persist the live prefix, even when the client disappeared and
        # an SSE write threw. On cancellation store only the prompt so a resume
        # of the same prompt reuses this KV.
        if finish_ref[] == "cancelled"
            # Prefill aborted mid-way: KV holds only a partial prompt, so any
            # stored prefix claim would be wrong. Drop it and skip disk save.
            lock(_PREFIX_LOCK) do
                delete!(_PREFIX_TOKENS, (UInt(engine.ctx.ptr), seq_id))
            end
        elseif !isempty(prefix_ptoks)
            # Stored tokens must equal what physically sits in KV (prompt +
            # generated), otherwise a later resume hits a position mismatch.
            prefix_tokens = gen_tokens
            _prefix_slot_finish!(engine, slot_seq, prefix_ptoks, prefix_tokens; seq_id = seq_id)
            if cancelled[] && !isempty(engine.cache_key)
                try
                    engine.cache_active = save_kv_cache!(engine.ctx, engine.cache_key;
                        name = engine.name, n_ctx = engine.n_ctx,
                        tokens = vcat(prefix_ptoks, gen_tokens))
                catch err
                    @debug "could not save KV cache on cancellation" model = engine.name exception = err
                end
            end
        end
        el = (time_ns() - started) / 1e9
        ft = first_token[]
        publish_metrics(; slot_meta..., active = false, model = engine.name,
                          phase = "idle", prompt_tokens = prompt_tokens,
                          generated = eval_count[], elapsed = el,
                          decode_tps = ft > 0 ? eval_count[] / max(time() - ft, 0.001) : 0.0,
                          prompt_tps = ft > 0 && prefill_start[] > 0 ?
                                       prompt_tokens / max(ft - prefill_start[], 0.001) : 0.0,
                          start_ts = start_ts)
    end
    if cancelled[]
        pending = ""
    else
        isempty(pending) || emit(pending)
    end
    if parse_tool_calls && !isempty(tool_buf)
        if tool_state === :inside
            print(tool_text, tool_buf, TOOL_CALL_CLOSE)
        elseif tool_state === :func
            print(tool_text, tool_buf, FUNC_CLOSE, TOOL_CALL_CLOSE)
        else
            emit_visible(tool_buf)
        end
        tool_buf = ""
    end
    isempty(engine.cache_key) || (engine.cache_active = true)
    finish = (cancelled[] || stop_hit[]) ? "stop" :
             (finish_ref[] == "length" ? "length" : "stop")
    elapsed = time_ns() - started
    if eval_count[] == 0 && prompt_tokens > 0 && !cancelled[]
        println(stderr, "[flootyhub] empty generation: prompt_tokens=", prompt_tokens,
                " finish=", finish, " model=", engine.name); flush(stderr)
    end
    text = String(take!(output))
    calls = parse_tool_calls ? _parse_tool_calls(String(take!(tool_text))) : Any[]
    return (
        text = text,
        thinking = String(take!(thinking_out)),
        tool_calls = calls,
        prompt_tokens = prompt_tokens,
        eval_count = eval_count[],
        finish_reason = finish,
        duration_ns = elapsed,
    )
end

mutable struct ModelHost
    lock::ReentrantLock
    engine::Union{Engine,Nothing}
    # Resident engines keyed by model name. `engine` is the most recently used
    # one, kept for the admin endpoints and default model selection.
    engines::Dict{String,Engine}
    n_ctx::Int
    n_gpu_layers::Int
    n_threads::Int
    loading::Ref{Bool}
    loading_name::Ref{String}
    last_used::Ref{Float64}
    cache_enabled::Bool
end

ModelHost(; n_ctx::Int = 0, n_gpu_layers::Int = 99, n_threads::Int = 4,
          cache_enabled::Bool = true) =
    ModelHost(ReentrantLock(), nothing, Dict{String,Engine}(), n_ctx,
              n_gpu_layers, n_threads, Ref(false), Ref(""), Ref(0.0),
              Bool(cache_enabled))

touch!(host::ModelHost) = (host.last_used[] = time(); nothing)

function _evict_engine!(host::ModelHost)
    isempty(host.engines) && return false
    victim_name = reduce((a, b) -> host.engines[a].last_used <= host.engines[b].last_used ?
                                   a : b, collect(keys(host.engines)))
    victim = host.engines[victim_name]
    delete!(host.engines, victim_name)
    close_engine!(victim)
    host.engine === victim && (host.engine = isempty(host.engines) ? nothing :
                               values(host.engines) |> first)
    @debug "evicted idle model engine" model = victim_name
    return true
end

function _ensure_engine_budget!(host::ModelHost; need_gb::Float64 = 0.0)
    max_models = something(tryparse(Int, get(ENV, "FLOOTY_PARALLEL_MAX_MODELS", "3")), 3)
    min_free = something(tryparse(Float64, get(ENV, "FLOOTY_PARALLEL_MIN_FREE_GB", "6")), 6.0)
    required = need_gb + min_free
    while !isempty(host.engines)
        free = _free_memory_gb()
        (length(host.engines) >= max_models || free < required) || break
        _evict_engine!(host)
    end
    return nothing
end

function host_engine!(host::ModelHost, name::AbstractString)
    name = strip_provider_prefix(String(name))
    cached = lock(host.lock) do
        e = get(host.engines, name, nothing)
        if e !== nothing
            e.last_used = time()
            host.engine = e
            touch!(host)
        end
        e
    end
    cached === nothing || return cached

    entry = model_entry(name)
    entry === nothing && error("model '$(name)' not found")
    host.loading[] = true
    host.loading_name[] = name
    try
        return lock(host.lock) do
            e = get(host.engines, name, nothing)
            if e !== nothing
                e.last_used = time()
                host.engine = e
                touch!(host)
                return e
            end
            need_gb = entry.size > 0 ? entry.size / 1024^3 : 0.0
            _ensure_engine_budget!(host; need_gb = need_gb)
            defaults = merge(model_defaults(entry), engine_live_settings())
            n_ctx_default = something(tryparse(Int, get(defaults, "ctx", "")), host.n_ctx)
            n_gpu_default = something(tryparse(Int, get(defaults, "ngl", get(defaults, "gpu", ""))), host.n_gpu_layers)
            n_threads_default = something(tryparse(Int, get(defaults, "threads", "")), host.n_threads)
            engine = Engine(entry; n_ctx = n_ctx_default,
                            n_gpu_layers = n_gpu_default,
                            n_threads = n_threads_default,
                            cache_enabled = host.cache_enabled)
            host.engines[name] = engine
            host.engine = engine
            np = something(tryparse(Int, get(ENV, "FLOOTY_SLOT_SEQUENCES", "")),
                           tryparse(Int, get(defaults, "np", "")), 1)
            configure_slots!(SLOT_MANAGER; max_sequences = np)
            touch!(host)
            return engine
        end
    finally
        host.loading[] = false
        host.loading_name[] = ""
    end
end

"Save KV slots and release one or all resident model engines."
function unload_model!(host::ModelHost; save::Bool = true, name::Union{Nothing,AbstractString}=nothing)::Bool
    targets = Engine[]
    return lock(host.lock) do
        if name === nothing
            append!(targets, values(host.engines))
            empty!(host.engines)
            host.engine = nothing
        else
            key = strip_provider_prefix(String(name))
            e = pop!(host.engines, key, nothing)
            e === nothing && return false
            push!(targets, e)
            host.engine === e && (host.engine = isempty(host.engines) ? nothing :
                                  first(values(host.engines)))
        end
        for engine in targets
            if save && !isempty(engine.cache_key) && engine.cache_active
                try
                    save_kv_cache!(engine.ctx, engine.cache_key;
                                   name = engine.name, n_ctx = engine.n_ctx,
                                   tokens = get(_PREFIX_TOKENS, (UInt(engine.ctx.ptr), 0), nothing))
                catch err
                    @debug "could not save llama.cpp KV cache" model = engine.name exception = err
                    try
                        remove_kv_cache!(engine.name)
                    catch
                    end
                end
            end
            FlootyLlamaCpp.safe_free_context(engine.ctx)
            FlootyLlamaCpp.safe_free_model(engine.model)
        end
        return true
    end
end

"Switch the active model, saving the current slot first. Returns its loaded info."
function preload_model!(host::ModelHost, name::AbstractString)
    engine = host_engine!(host, name)
    return loaded_model_info(host)
end

"""
    reload_model!(host) -> Union{Nothing,Dict}

Reload the ACTIVE model so engine/load-time settings (`np`, `ctx`, `ctk`, `ctv`,
`fa`, `ngl`, …) take effect: save the current KV slot, free the model, then load
it again with the current LIVE engine settings layered over model defaults. Waits
for any in-flight generation (which holds `host.lock`) to finish. Returns the new
loaded info, or `nothing` when no model is loaded.
"""
function reload_model!(host::ModelHost; name::Union{Nothing,AbstractString}=nothing)
    target = lock(host.lock) do
        e = name === nothing ? host.engine : get(host.engines, strip_provider_prefix(String(name)), nothing)
        e === nothing && return nothing
        delete!(host.engines, e.name)
        host.engine === e && (host.engine = nothing)
        e
    end
    target === nothing && return nothing
    close_engine!(target)              # locks engine.lock, saves KV, frees
    host_engine!(host, target.name)    # reload with merged LIVE engine settings
    return loaded_model_info(host)
end

function unload_idle!(host::ModelHost, timeout::Real)
    timeout > 0 || return false
    unloaded = String[]
    lock(host.lock) do
        for (name, engine) in collect(host.engines)
            time() - engine.last_used < timeout && continue
            delete!(host.engines, name)
            host.engine === engine && (host.engine = isempty(host.engines) ? nothing :
                                       first(values(host.engines)))
            push!(unloaded, name)
            close_engine!(engine)
        end
        isempty(unloaded) || (host.last_used[] = 0.0)
    end
    for name in unloaded
        @info "unloaded idle model" model = name timeout = timeout
    end
    return !isempty(unloaded)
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
