const CORS_HEADERS = [
    "Access-Control-Allow-Origin" => "*",
    "Access-Control-Allow-Headers" => "Content-Type, Authorization, X-Flooty-Client-Id",
    "Access-Control-Allow-Methods" => "GET, POST, OPTIONS",
]

function _tegrastats_gpu()
    bin = Sys.which("tegrastats")
    if bin === nothing
        candidate = "/usr/bin/tegrastats"
        bin = isfile(candidate) ? candidate : nothing
    end
    bin === nothing && return Dict{String,Any}()
    output = try
        read(ignorestatus(`timeout 2 $bin --interval 1000`), String)
    catch
        try
            open(`$bin --interval 1000`, "r") do io
                readline(io)
            end
        catch
            return Dict{String,Any}()
        end
    end
    isempty(output) && return Dict{String,Any}()
    info = Dict{String,Any}("source" => "tegrastats", "raw" => strip(output))
    m = match(r"RAM\s+(\d+)/(\d+)MB", output)
    if m !== nothing
        info["ram_used_mb"] = parse(Int, m.captures[1])
        info["ram_total_mb"] = parse(Int, m.captures[2])
    end
    m = match(r"SWAP\s+(\d+)/(\d+)MB", output)
    if m !== nothing
        info["swap_used_mb"] = parse(Int, m.captures[1])
        info["swap_total_mb"] = parse(Int, m.captures[2])
    end
    m = match(r"GR3D_FREQ\s+(\d+)%", output)
    m !== nothing && (info["gpu_util_percent"] = parse(Int, m.captures[1]))
    m = match(r"GPU@([0-9.]+)C", output)
    m !== nothing && (info["gpu_temp_c"] = parse(Float64, m.captures[1]))
    return info
end

function _nvidia_smi_gpu()
    bin = Sys.which("nvidia-smi")
    if bin === nothing
        candidate = "/usr/bin/nvidia-smi"
        bin = isfile(candidate) ? candidate : nothing
    end
    bin === nothing && return Dict{String,Any}()
    raw = try
        read(`$bin --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits`, String)
    catch
        return Dict{String,Any}()
    end
    parts = [strip(x) for x in split(first(split(raw, '\n')), ',')]
    length(parts) < 6 && return Dict{String,Any}()
    return Dict{String,Any}(
        "source" => "nvidia-smi", "name" => parts[1],
        "ram_total_mb" => tryparse(Int, parts[2]), "ram_used_mb" => tryparse(Int, parts[3]),
        "ram_free_mb" => tryparse(Int, parts[4]),
        "gpu_util_percent" => tryparse(Int, parts[5]),
        "gpu_temp_c" => tryparse(Float64, parts[6]),
        "raw" => strip(first(split(raw, '\n'))),
    )
end

function _gpu_status(host::ModelHost)
    info = _nvidia_smi_gpu()
    isempty(info) && (info = _tegrastats_gpu())
    info["loaded_model"] = loaded_model_info(host; blocking = false)
    info["saved_slots"] = kv_cache_slots()
    isempty(info) && (info["source"] = "unavailable")
    return info
end

function _run_gpu_lease_command(cmd::AbstractString, timeout::Real; max_bytes::Integer = 8 * 1024 * 1024)
    isempty(strip(cmd)) && return (ok = false, output = "no command", error = "", exitcode = -1, timed_out = false)
    out = IOBuffer()
    err = IOBuffer()
    proc = try
        run(pipeline(`/bin/sh -c $cmd`; stdout = out, stderr = err); wait = false)
    catch e
        return (ok = false, output = "", error = sprint(showerror, e), exitcode = -1, timed_out = false)
    end
    deadline = time() + max(1.0, Float64(timeout))
    timed_out = false
    while !Base.process_running(proc)
        sleep(0.05)
    end
    while Base.process_running(proc) && time() < deadline
        sleep(0.1)
    end
    if Base.process_running(proc)
        timed_out = true
        try; kill(proc, Base.SIGTERM); catch; end
        for _ in 1:50
            Base.process_running(proc) || break
            sleep(0.1)
        end
        Base.process_running(proc) && try; kill(proc, Base.SIGKILL); catch; end
    end
    exitcode = try
        wait(proc)
        0
    catch e
        e isa Base.ProcessFailedException ? Int(e.exitcode) : -1
    end
    output = String(take!(out))
    error = String(take!(err))
    length(output) > max_bytes && (output = first(output, max_bytes) * "\n[truncated]")
    length(error) > max_bytes && (error = first(error, max_bytes) * "\n[truncated]")
    return (ok = exitcode == 0 && !timed_out, output = output,
            error = error, exitcode = exitcode, timed_out = timed_out)
end

function _model_gpu_lease!(host::ModelHost, obj)
    cmd = as_string(json_get(obj, :cmd, json_get(obj, :command, "")))
    timeout = try
        Float64(json_get(obj, :timeout, 600.0))
    catch
        600.0
    end
    loaded = loaded_model_info(host; blocking = false)
    name = as_string(json_get(obj, :model, loaded === nothing ? "" : loaded.name))
    saved_slot = loaded !== nothing
    unloaded = saved_slot && unload_model!(host; save = true)
    result = try
        _run_gpu_lease_command(cmd, timeout)
    finally
        if !isempty(name)
            try
                preload_model!(host, name)
            catch err
                @warn "GPU lease failed to reload model" model = name exception = err
            end
        end
    end
    return (success = result.ok, command = cmd, timeout_s = timeout,
            saved_slot = saved_slot, unloaded = unloaded,
            reloaded = !isempty(name), timed_out = result.timed_out,
            exitcode = result.exitcode, output = result.output,
            error = result.error,
            loaded = loaded_model_info(host; blocking = false),
            slots = kv_cache_slots())
end

function request_path(target::AbstractString)
    return String(first(split(String(target), '?'; limit = 2)))
end

function write_headers(http, headers)
    for (k, v) in CORS_HEADERS
        HTTP.setheader(http, k => v)
    end
    for (k, v) in headers
        HTTP.setheader(http, k => v)
    end
end

function send_bytes(http, status::Int, body::AbstractString;
                    content_type = "application/json; charset=utf-8",
                    headers = Pair{String,String}[])
    HTTP.setstatus(http, status)
    write_headers(http, ["Content-Type" => content_type,
                         "Content-Length" => string(sizeof(body)), headers...])
    HTTP.startwrite(http)
    write(http, body)
    return nothing
end

send_json(http, status::Int, obj; headers = Pair{String,String}[]) =
    send_bytes(http, status, JSON.json(obj); headers = headers)

error_status(err) = err isa ArgumentError ? 400 : 500

function send_error(http, status::Int, message::AbstractString; openai::Bool = false,
                    headers = Pair{String,String}[])
    if openai
        return send_json(http, status,
                         (error = (message = String(message),
                                   type = status == 404 ? "not_found_error" : "invalid_request_error",
                                   code = status),); headers = headers)
    end
    return send_json(http, status, (error = String(message),); headers = headers)
end

function start_stream(http, content_type::AbstractString)
    HTTP.setstatus(http, 200)
    write_headers(http, ["Content-Type" => content_type,
                         "Cache-Control" => "no-cache",
                         "Connection" => "keep-alive",
                         "Transfer-Encoding" => "chunked"])
    HTTP.startwrite(http)
    return nothing
end

function stream_write(http, data::AbstractString)
    write(http, data)
    flush(http.stream)
    return nothing
end

function finish_stream(http)
    return nothing
end

# ─── Optional upstream delegation to llama.cpp's jinja parser ────────────────
# When FLOOTYHUB_UPSTREAM_URL is set, FlootyHub forwards chat requests VERBATIM
# to an external llama.cpp server (`llama-server --jinja`) and copies the
# response back unchanged. This DELEGATES reasoning-content and tool-call
# parsing to llama.cpp's own template engine, which understands model-specific
# reasoning channels (e.g. Qwen4) that a hand-rolled ` thinks` splitter cannot —
# so `reasoning_content` / `tool_calls` arrive clean and nothing leaks into
# `content`. Default OFF: leave the env unset to keep the in-process engine.
const HUB_UPSTREAM_URL = get(ENV, "FLOOTYHUB_UPSTREAM_URL", "")
const HUB_UPSTREAM_MODEL = get(ENV, "FLOOTYHUB_UPSTREAM_MODEL", "")

function upstream_enabled()
    return !isempty(strip(HUB_UPSTREAM_URL))
end

function upstream_forward(http, obj; openai::Bool)
    upstream_enabled() || return false
    obj isa AbstractDict || return false
    alias = strip(HUB_UPSTREAM_MODEL)
    isempty(alias) || (obj["model"] = alias)
    path = openai ? "/v1/chat/completions" : "/api/chat"
    url = String(rstrip(HUB_UPSTREAM_URL, '/')) * path
    body = JSON.json(obj; omit_null = true)
    streaming = as_bool(json_get(obj, :stream, false))
    hdrs = ["Content-Type" => "application/json"]
    if !streaming
        resp = try
            HTTP.post(url, hdrs, body; readtimeout = 900)
        catch err
            send_error(http, 502, "upstream inference failed: " * sprint(showerror, err);
                       openai = openai)
            return true
        end
        HTTP.setstatus(http, resp.status)
        ctype = try
            String(HTTP.header(resp, "Content-Type", "application/json"))
        catch
            "application/json"
        end
        write_headers(http, ["Content-Type" => ctype,
                             "Access-Control-Allow-Origin" => "*"])
        HTTP.startwrite(http)
        write(http, resp.body)
        flush(http.stream)
        return true
    end
    start_stream(http, "text/event-stream")
    try
        HTTP.open("POST", url; headers = hdrs) do io
            write(io, body)
            closewrite(io)
            startread(io)
            while !eof(io)
                chunk = readavailable(io)
                isempty(chunk) && continue
                write(http, chunk)
                flush(http.stream)
            end
        end
    catch err
        try
            write(http, "data: " * JSON.json((error = (message = sprint(showerror, err),),)) * "\n\n")
            flush(http.stream)
        catch
        end
    end
    return true
end


function default_model_name_choice(host::ModelHost)
    lock(host.lock) do
        host.engine !== nothing && return host.engine.name
    end
    models = installed_models()
    isempty(models) && return ""
    return models[1].name
end

function ollama_details(entry::ModelEntry)
    family = entry.family
    return (
        parent_model = "",
        format = "gguf",
        family = family,
        families = [family],
        parameter_size = entry.parameters,
        quantization_level = entry.quant,
    )
end

function ollama_tags()
    models = Vector{NamedTuple{(:name,:model,:modified_at,:size,:digest,:details),Tuple{String,String,String,Int64,String,Any}}}()
    for entry in installed_models()
        model_available(entry) || continue
        digest = "sha256:" * entry.sha256
        push!(models, (
            name = entry.name,
            model = entry.name,
            modified_at = isempty(entry.created_at) ? now_rfc3339() : entry.created_at,
            size = entry.size,
            digest = digest,
            details = ollama_details(entry),
        ))
    end
    return (models = models,)
end

function openai_model_list()
    data = Vector{NamedTuple{(:id,:object,:created,:owned_by),Tuple{String,String,Int,String}}}()
    for entry in installed_models()
        model_available(entry) || continue
        push!(data, (
            id = entry.name,
            object = "model",
            created = 0,
            owned_by = "flootyhub",
        ))
    end
    return (object = "list", data = data)
end

# ── Live generation settings (change at runtime, no restart) ─────────────────
# Overrides model-defaults for subsequent requests; a request's explicit fields
# still win. Covers sampler + output + reasoning-effort knobs. Slots/KV runtime
# ops live at /api/model/slots, /api/model/cache/clear, /api/model/load|unload.
const LIVE_SETTINGS = Dict{String,Any}()
const LIVE_SETTINGS_LOCK = ReentrantLock()
const LIVE_SETTING_KEYS = Set(["temperature", "top_p", "top_k", "min_p",
    "repeat_penalty", "frequency_penalty", "presence_penalty", "seed",
    "num_predict", "max_tokens", "max_completion_tokens", "reasoning_effort"])
# Engine (load-time) settings. Unlike sampler knobs these only take effect when
# the model is (re)loaded, so changing one of them triggers a live reload
# (save KV → free → reload) with the new values layered over model defaults.
const ENGINE_SETTING_KEYS = Set(["np", "ctx", "ngl", "gpu", "ctk", "ctv", "fa",
    "batch", "ubatch", "threads", "ot", "ple", "lzm"])
# Runtime toggles: no reload needed, applied immediately.
const RUNTIME_SETTING_KEYS = Set(["prefix_kv"])

_setting_string(v) = v === nothing ? "" :
    (v isa AbstractString ? String(v) : (v isa Bool ? (v ? "on" : "off") : string(v)))

"Engine/load-time overrides currently set in LIVE settings (string-valued)."
function engine_live_settings()::Dict{String,String}
    lock(LIVE_SETTINGS_LOCK) do
        out = Dict{String,String}()
        for (k, v) in LIVE_SETTINGS
            ks = String(k)
            ks in ENGINE_SETTING_KEYS && (out[ks] = _setting_string(v))
        end
        out
    end
end

"Whether `d` contains any key that only takes effect on an engine (re)load."
engine_settings_changed(d) = any(String(k) in ENGINE_SETTING_KEYS for k in keys(d))

live_settings() = lock(LIVE_SETTINGS_LOCK) do
    copy(LIVE_SETTINGS)
end

function set_live_settings!(d)
    lock(LIVE_SETTINGS_LOCK) do
        for (k, v) in d
            k = String(k)
            (k in LIVE_SETTING_KEYS || k in ENGINE_SETTING_KEYS ||
             k in RUNTIME_SETTING_KEYS) || continue
            if k == "prefix_kv" && v !== nothing
                set_prefix_kv!(as_bool(v))
            end
            v === nothing ? delete!(LIVE_SETTINGS, k) : (LIVE_SETTINGS[k] = v)
        end
        copy(LIVE_SETTINGS)
    end
end

clear_live_settings!() = lock(LIVE_SETTINGS_LOCK) do
    empty!(LIVE_SETTINGS)
    copy(LIVE_SETTINGS)
end

function request_options(obj; openai::Bool = false)
    opts = json_get(obj, :options, nothing)
    source = opts === nothing ? obj : opts
    model_name = String(something(json_get(obj, :model, nothing),
                                  json_get(obj, :name, nothing), ""))
    entry = isempty(model_name) ? nothing : model_entry(model_name)
    base = entry === nothing ? Dict{String,String}() : model_defaults(entry)
    # LIVE settings override the model defaults; request-explicit still wins.
    defaults = merge(base, live_settings())
    getopt(key, default) = begin
        v = json_get(source, key, nothing)
        v === nothing ? get(defaults, key, default) : v
    end
    max_tokens = openai ?
        as_int(json_get(obj, :max_completion_tokens,
                        json_get(obj, :max_tokens, getopt(:num_predict, 256)))) :
        as_int(getopt(:num_predict, 256))
    max_tokens <= 0 && (max_tokens = 256)
    temperature = Float64(getopt(:temperature, 0.8))
    top_p = Float64(getopt(:top_p, 0.95))
    top_k = as_int(getopt(:top_k, 40))
    min_p = Float64(getopt(:min_p, 0.05))
    repeat_penalty = Float64(getopt(:repeat_penalty, 1.1))
    seed_value = as_int(getopt(:seed, 0))
    reasoning_effort = lowercase(String(getopt(:reasoning_effort,
                                               get(defaults, "reasoning_effort", "high"))))
    reasoning_effort in ("xhigh", "high", "low", "off") || (reasoning_effort = "high")
    # Vendor sampling pair for non-thinking mode (model card / playbook):
    # temp 0.7, top_p 0.80, presence_penalty 1.5, unless the request set them.
    if reasoning_effort == "off"
        json_get(source, :temperature, nothing) === nothing && (temperature = 0.7)
        json_get(source, :top_p, nothing) === nothing && (top_p = 0.80)
    end
    presence_penalty = Float64(getopt(:presence_penalty,
        reasoning_effort == "off" ? 1.5 : 0.0))
    return (
        max_tokens = max_tokens,
        temperature = temperature,
        top_p = top_p,
        top_k = top_k,
        min_p = min_p,
        repeat_penalty = repeat_penalty,
        frequency_penalty = Float64(getopt(:frequency_penalty, 0.0)),
        presence_penalty = presence_penalty,
        seed = UInt32(seed_value & 0xffffffff),
        stop = as_stops(json_get(obj, :stop, nothing)),
        reasoning_effort = reasoning_effort,
    )
end

function generation_kwargs(opts)
    return (
        max_tokens = opts.max_tokens,
        temperature = opts.temperature,
        top_k = opts.top_k,
        top_p = opts.top_p,
        min_p = opts.min_p,
        repeat_penalty = opts.repeat_penalty,
        frequency_penalty = opts.frequency_penalty,
        presence_penalty = opts.presence_penalty,
        seed = opts.seed,
        stop = opts.stop,
    )
end

"""
    _request_client_id(http, obj) -> Union{String,Nothing}

Prefer the explicit Flooty client header, then OpenAI's standard `user` field.
"""
function _request_client_id(http, obj)
    header = try
        HTTP.header(http.message, "X-Flooty-Client-Id", "")
    catch
        ""
    end
    user = json_get(obj, :user, nothing)
    id = isempty(header) ? (user === nothing ? "" : as_string(user)) : header
    return isempty(id) ? nothing : String(id)
end

function run_chat(host::ModelHost, model::AbstractString, messages;
                  on_token = nothing, on_thinking = nothing, tools = nothing,
                  should_stop = nothing, client_id = nothing,
                  opts = request_options((;)))
    slot = acquire_slot!(SLOT_MANAGER, client_id)
    try
        engine = host_engine!(host, model)
        prompt = chat_prompt(engine, messages; reasoning_effort = opts.reasoning_effort,
                             tools = tools)
        if get(ENV, "FLOOTY_DUMP_PROMPT", "0") == "1"
            println(stderr, "[dbg] PROMPT_TAIL ", repr(last(prompt, 1200))); flush(stderr)
        end
        thinking_prefill = endswith(prompt, FlootyLlamaCpp.REASONING_OPEN)
        # Feed the SAME messages to the parser session so prompt rendering and
        # output parsing (both via llama.cpp) agree on the reasoning state.
        recs = IOBuffer()
        for m in messages
            r = String(json_get(m, :role, "user"))
            c = json_get(m, :content, "")
            cs = c isa AbstractString ? String(c) : JSON.json(c)
            print(recs, r, '\x1f', cs, '\x1e')
        end
        result = generate_text(engine, prompt; slot..., generation_kwargs(opts)...,
                               chat_records = String(take!(recs)),
                               on_token = on_token, on_thinking = on_thinking,
                               thinking_prefill = thinking_prefill,
                               parse_tool_calls = tools !== nothing,
                               should_stop = should_stop)
        if get(ENV, "FLOOTY_DUMP_PROMPT", "0") == "1"
        try
                dump_dir = joinpath(homedir(), ".flooty", "log")
                isdir(dump_dir) || mkpath(dump_dir)
                open(joinpath(dump_dir, "flooty-dump.txt"), "w") do io
                    println(io, "=== PROMPT (", length(prompt), " chars, n_ctx=", engine.n_ctx, ") ===")
                    println(io, prompt)
                    println(io, "=== TEXT ===")
                    println(io, result.text)
                    println(io, "=== THINKING ===")
                    println(io, result.thinking)
                    println(io, "=== FINISH ===")
                    println(io, result.finish_reason)
                    println(io, "=== TOOL_CALLS ===", length(result.tool_calls))
                end
            catch
            end
        end
        touch!(host)
        return result
    finally
        release_slot!(SLOT_MANAGER, slot)
    end
end

function _ollama_tool_call(call)
    fn = json_get(call, :function, call)
    name = as_string(json_get(fn, :name, ""))
    args = json_get(fn, :arguments, Dict{String,Any}())
    if args isa AbstractString
        args = try
            JSON.parse(args; dicttype = Dict{String,Any})
        catch
            Dict{String,Any}()
        end
    end
    data = Dict{String,Any}("function" => Dict{String,Any}("name" => name,
                                                           "arguments" => args))
    id = json_get(call, :id, nothing)
    id === nothing || (data["id"] = as_string(id))
    return data
end

function _assistant_message(content::AbstractString, thinking::AbstractString,
                            calls = Any[])
    message = Dict{String,Any}("role" => "assistant", "content" => content)
    isempty(thinking) || (message["thinking"] = thinking)
    isempty(calls) || (message["tool_calls"] = [_ollama_tool_call(c) for c in calls])
    return message
end

function _openai_assistant_message(content::AbstractString, thinking::AbstractString,
                                   calls = Any[])
    message = Dict{String,Any}("role" => "assistant", "content" => content)
    isempty(thinking) || (message["reasoning_content"] = thinking)
    isempty(calls) || (message["tool_calls"] = calls)
    return message
end

function handle_ollama_chat(http, host::ModelHost, obj)
    upstream_forward(http, obj; openai = false) && return nothing
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed")
    messages = json_get(obj, :messages, nothing)
    messages === nothing && return send_error(http, 400, "messages is required")
    opts = request_options(obj)
    tools = json_get(obj, :tools, nothing)
    streaming = as_bool(json_get(obj, :stream, true))
    created = now_rfc3339()
    id = "chatcmpl-" * string(time_ns())

    if !streaming
        result = try
            run_chat(host, model, collect(messages); opts = opts, tools = tools,
                 client_id = _request_client_id(http, obj),
                     should_stop = () -> !isopen(http) || _socket_gone(http))
        catch err
            return send_error(http, error_status(err), sprint(showerror, err))
        end
        return send_json(http, 200, (
            model = model,
            created_at = created,
            message = _assistant_message(result.text, result.thinking,
                                         result.tool_calls),
            done = true,
            done_reason = isempty(result.tool_calls) ? result.finish_reason : "tool_calls",
            total_duration = result.duration_ns,
            load_duration = 0,
            prompt_eval_count = result.prompt_tokens,
            prompt_eval_duration = 0,
            eval_count = result.eval_count,
            eval_duration = result.duration_ns,
        ))
    end

    start_stream(http, "application/x-ndjson")
    result = try
        run_chat(host, model, collect(messages); opts = opts, tools = tools,
                 client_id = _request_client_id(http, obj),
                 should_stop = () -> !isopen(http) || _socket_gone(http),
                 on_token = piece -> begin
            stream_write(http, JSON.json((
                model = model,
                created_at = created,
                message = (role = "assistant", content = piece),
                done = false,
            )) * "\n")
        end,
                 on_thinking = piece -> begin
            stream_write(http, JSON.json((
                model = model,
                created_at = created,
                message = (role = "assistant", content = "", thinking = piece),
                done = false,
            )) * "\n")
        end)
    catch err
        stream_write(http, JSON.json((error = sprint(showerror, err),)) * "\n")
        finish_stream(http)
        return nothing
    end
    if !isempty(result.tool_calls)
        stream_write(http, JSON.json((
            model = model,
            created_at = created,
            message = _assistant_message("", "", result.tool_calls),
            done = false,
        )) * "\n")
    end
    stream_write(http, JSON.json((
        model = model,
        created_at = now_rfc3339(),
        message = (role = "assistant", content = ""),
        done = true,
        done_reason = isempty(result.tool_calls) ? result.finish_reason : "tool_calls",
        total_duration = result.duration_ns,
        load_duration = 0,
        prompt_eval_count = result.prompt_tokens,
        prompt_eval_duration = 0,
        eval_count = result.eval_count,
        eval_duration = result.duration_ns,
    )) * "\n")
    finish_stream(http)
    return nothing
end

function handle_ollama_generate(http, host::ModelHost, obj)
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed")
    prompt = as_string(json_get(obj, :prompt, ""))
    opts = request_options(obj)
    opts = merge(opts, (stop = vcat(as_stops(json_get(obj, :stop, nothing)), opts.stop),))
    streaming = as_bool(json_get(obj, :stream, true))
    created = now_rfc3339()

    if !streaming
        result = try
            engine = host_engine!(host, model)
            result = generate_text(engine, prompt; generation_kwargs(opts)...,
                                   should_stop = () -> !isopen(http) || _socket_gone(http))
            touch!(host)
            result
        catch err
            return send_error(http, error_status(err), sprint(showerror, err))
        end
        return send_json(http, 200, (
            model = model,
            created_at = created,
            response = result.text,
            done = true,
            done_reason = result.finish_reason,
            context = Int[],
            total_duration = result.duration_ns,
            prompt_eval_count = result.prompt_tokens,
            eval_count = result.eval_count,
        ))
    end

    start_stream(http, "application/x-ndjson")
    result = try
        engine = host_engine!(host, model)
        generate_text(engine, prompt; generation_kwargs(opts)...,
                      should_stop = () -> !isopen(http) || _socket_gone(http), on_token = piece -> begin
                stream_write(http, JSON.json((
                    model = model,
                    created_at = created,
                    response = piece,
                    done = false,
                )) * "\n")
            end)
    catch err
        stream_write(http, JSON.json((error = sprint(showerror, err),)) * "\n")
        finish_stream(http)
        return nothing
    end
    stream_write(http, JSON.json((
        model = model,
        created_at = now_rfc3339(),
        response = "",
        done = true,
        done_reason = result.finish_reason,
        context = Int[],
        total_duration = result.duration_ns,
        prompt_eval_count = result.prompt_tokens,
        eval_count = result.eval_count,
    )) * "\n")
    finish_stream(http)
    return nothing
end

# ── SystemOne / decision endpoint ────────────────────────────────────────────
# llama.cpp can't emit true SystemOne probabilities, so we ask the engine for a
# structured JSON answer and fill the contract (noul/score/choice). This lets
# decision-class models work through FlootyHub (and therefore over P2P) as well
# as against native Ollama decision models.
function _systemone_num(x, d::Float64 = 0.0)::Float64
    x isa Number && return Float64(x)
    x === true && return 1.0
    x === false && return 0.0
    x isa AbstractString && return something(tryparse(Float64, strip(x)), d)
    return d
end

function handle_systemone(http, host::ModelHost, obj)
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed")
    state = json_get(obj, :state, nothing)
    questions = json_get(obj, :questions, nothing)
    questions isa AbstractDict ||
        return send_error(http, 400, "questions (object) is required")
    qbuf = IOBuffer()
    for (name, q) in questions
        t = as_string(json_get(q, :type, "noul"), "noul")
        instr = json_get(q, :instructions, "")
        crit = json_get(q, :criteria, nothing)
        println(qbuf, "- ", String(name), " [", t, "]: ",
                instr isa AbstractString ? instr : JSON.json(instr))
        crit === nothing || println(qbuf, "  criteria: ", JSON.json(crit))
    end
    state_str = state isa AbstractString ? String(state) : JSON.json(state)
    sys = "You are a decision model for a terminal agent. Answer EVERY question " *
          "about STATE. Reply with ONLY a JSON object {\"answers\": {<name>: <answer>}} " *
          "where noul answers are {\"noul\": <prob 0..1 of TRUE>}, score answers are " *
          "{\"score\": <0..1>}, and choice answers are {\"choice\": <option name>}."
    messages = [Dict("role" => "system", "content" => sys),
                Dict("role" => "user",
                     "content" => "STATE:\n" * state_str * "\n\nQUESTIONS:\n" *
                                  String(take!(qbuf)))]
    opts = request_options(Dict{String,Any}("model" => model, "temperature" => 0.0))
    result = try
        run_chat(host, model, messages; opts = opts,
                 client_id = _request_client_id(http, obj),
                 should_stop = () -> !isopen(http) || _socket_gone(http))
    catch err
        return send_error(http, error_status(err), sprint(showerror, err))
    end
    parsed = try
        m = match(r"\{.*\}s", String(result.text))
        m === nothing ? nothing : JSON.parse(m.match; dicttype = Dict{String,Any})
    catch
        nothing
    end
    raws = parsed isa AbstractDict ? get(parsed, "answers", nothing) : nothing
    answers = Dict{String,Any}()
    for (name, q) in questions
        t = as_string(json_get(q, :type, "noul"), "noul")
        r = raws isa AbstractDict ? get(raws, String(name), nothing) : nothing
        if t == "score"
            v = r isa AbstractDict ? _systemone_num(get(r, "score", 0.0)) : 0.0
            answers[String(name)] = Dict{String,Any}("type" => "score",
                "score" => clamp(v, 0.0, 1.0), "legend" => Dict{String,String}(),
                "probabilities" => Dict{String,Float64}(), "confidence" => 0.5)
        elseif t == "choice"
            c = r isa AbstractDict ? as_string(get(r, "choice", "")) : ""
            answers[String(name)] = Dict{String,Any}("type" => "choice",
                "choice" => c, "probabilities" => Dict{String,Float64}(),
                "confidence" => 0.5)
        else
            v = r isa AbstractDict ? _systemone_num(get(r, "noul", 0.0)) : 0.0
            answers[String(name)] = Dict{String,Any}("type" => "noul",
                "noul" => clamp(v, 0.0, 1.0))
        end
    end
    return send_json(http, 200, (model = model, answers = answers,
        usage = (input_tokens = result.prompt_tokens,
                 output_tokens = result.eval_count)))
end

function handle_openai_chat(http, host::ModelHost, obj)
    upstream_forward(http, obj; openai = true) && return nothing
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed"; openai = true)
    messages = json_get(obj, :messages, nothing)
    messages === nothing && return send_error(http, 400, "messages is required"; openai = true)
    opts = request_options(obj; openai = true)
    if opts.max_tokens <= 1
        return send_error(http, 400,
            "max_completion_tokens=$(opts.max_tokens) leaves no room for a " *
            "response; the conversation context is nearly full. Start a new " *
            "session or compact the conversation."; openai = true)
    end
    tools = json_get(obj, :tools, nothing)
    streaming = as_bool(json_get(obj, :stream, false))
    created = floor(Int, time())
    id = "chatcmpl-" * string(time_ns())

    if !streaming
        result = try
            run_chat(host, model, collect(messages); opts = opts, tools = tools,
                 client_id = _request_client_id(http, obj),
                     should_stop = () -> !isopen(http) || _socket_gone(http))
        catch err
            return send_error(http, error_status(err), sprint(showerror, err); openai = true)
        end
        return send_json(http, 200, (
            id = id,
            object = "chat.completion",
            created = created,
            model = model,
            choices = [(index = 0,
                        message = _openai_assistant_message(result.text, result.thinking,
                                                            result.tool_calls),
                        finish_reason = !isempty(result.tool_calls) ? "tool_calls" :
                                        (result.finish_reason == "length" ? "length" : "stop"))],
            usage = (prompt_tokens = result.prompt_tokens,
                     completion_tokens = result.eval_count,
                     total_tokens = result.prompt_tokens + result.eval_count),
        ))
    end

    start_stream(http, "text/event-stream")
    function sse(obj)
        stream_write(http, "data: " * JSON.json(obj) * "\n\n")
    end
    sse((id = id, object = "chat.completion.chunk", created = created, model = model,
         choices = [(index = 0, delta = (role = "assistant",), finish_reason = nothing)]))
    # Hot/cold status markers before generation begins. Clients that do not
    # understand the extra `flooty` field see an empty-content no-op delta.
    name = strip_provider_prefix(model)
    cold = lock(host.lock) do
        engine = host.engine
        engine === nothing || engine.name != name
    end
    if cold
        sse((id = id, object = "chat.completion.chunk", created = created, model = model,
             choices = [(index = 0, delta = (content = "",), finish_reason = nothing)],
             flooty = (status = "model_loading", model = name)))
        # Load now so later `run_chat` host_engine! hits the fast path.
        try
            lock(host.lock) do
                host_engine!(host, name)
            end
            sse((id = id, object = "chat.completion.chunk", created = created, model = model,
                 choices = [(index = 0, delta = (content = "",), finish_reason = nothing)],
                 flooty = (status = "model_ready", model = name)))
        catch err
            sse((error = (message = sprint(showerror, err), type = "server_error"),))
            stream_write(http, "data: [DONE]\n\n")
            finish_stream(http)
            return nothing
        end
    end
    result = try
        run_chat(host, model, collect(messages); opts = opts, tools = tools,
                 client_id = _request_client_id(http, obj),
                 should_stop = () -> !isopen(http) || _socket_gone(http),
                 on_token = piece -> begin
            sse((id = id, object = "chat.completion.chunk", created = created, model = model,
                 choices = [(index = 0, delta = (content = piece,), finish_reason = nothing)]))
        end,
                 on_thinking = piece -> begin
            sse((id = id, object = "chat.completion.chunk", created = created, model = model,
                 choices = [(index = 0, delta = (reasoning_content = piece,), finish_reason = nothing)]))
        end)
    catch err
        sse((error = (message = sprint(showerror, err), type = "server_error"),))
        stream_write(http, "data: [DONE]\n\n")
        finish_stream(http)
        return nothing
    end
    if !isempty(result.tool_calls)
        calls = [merge(Dict{String,Any}(c), Dict{String,Any}("index" => i - 1))
                 for (i, c) in enumerate(result.tool_calls)]
        sse((id = id, object = "chat.completion.chunk", created = created, model = model,
             choices = [(index = 0, delta = (tool_calls = calls,),
                         finish_reason = nothing)]))
    end
    include_usage = false
    sopts = json_get(obj, :stream_options, nothing)
    if sopts isa AbstractDict
        include_usage = as_bool(json_get(sopts, :include_usage, false))
    end
    terminal = Dict{String,Any}(
        "id" => id, "object" => "chat.completion.chunk", "created" => created,
        "model" => model,
        "choices" => [Dict{String,Any}(
            "index" => 0, "delta" => Dict{String,Any}(),
            "finish_reason" => !isempty(result.tool_calls) ? "tool_calls" :
                               (result.finish_reason == "length" ? "length" : "stop"))],
    )
    if include_usage
        terminal["usage"] = Dict{String,Any}(
            "prompt_tokens" => result.prompt_tokens,
            "completion_tokens" => result.eval_count,
            "total_tokens" => result.prompt_tokens + result.eval_count,
        )
    end
    sse(terminal)
    stream_write(http, "data: [DONE]\n\n")
    finish_stream(http)
    return nothing
end

function handle_openai_completions(http, host::ModelHost, obj)
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed"; openai = true)
    prompt = as_string(json_get(obj, :prompt, ""))
    opts = request_options(obj; openai = true)
    if opts.max_tokens <= 1
        return send_error(http, 400,
            "max_completion_tokens=$(opts.max_tokens) leaves no room for a " *
            "response; the conversation context is nearly full. Start a new " *
            "session or compact the conversation."; openai = true)
    end
    streaming = as_bool(json_get(obj, :stream, false))
    created = floor(Int, time())
    id = "cmpl-" * string(time_ns())

    if !streaming
        result = try
            engine = host_engine!(host, model)
            result = generate_text(engine, prompt; generation_kwargs(opts)...,
                                   should_stop = () -> !isopen(http) || _socket_gone(http))
            touch!(host)
            result
        catch err
            return send_error(http, error_status(err), sprint(showerror, err); openai = true)
        end
        return send_json(http, 200, (
            id = id, object = "text_completion", created = created, model = model,
            choices = [(index = 0, text = result.text,
                        finish_reason = result.finish_reason == "length" ? "length" : "stop")],
            usage = (prompt_tokens = result.prompt_tokens,
                     completion_tokens = result.eval_count,
                     total_tokens = result.prompt_tokens + result.eval_count),
        ))
    end

    start_stream(http, "text/event-stream")
    result = try
        engine = host_engine!(host, model)
        result = generate_text(engine, prompt; generation_kwargs(opts)...,
                                should_stop = () -> !isopen(http) || _socket_gone(http), on_token = piece -> begin
                stream_write(http, "data: " * JSON.json((
                    id = id, object = "text_completion", created = created, model = model,
                    choices = [(index = 0, text = piece, finish_reason = nothing)],
                )) * "\n\n")
            end)
            touch!(host)
            result
    catch err
        stream_write(http, "data: " * JSON.json((error = (message = sprint(showerror, err),),)) * "\n\n")
        stream_write(http, "data: [DONE]\n\n")
        finish_stream(http)
        return nothing
    end
    stream_write(http, "data: " * JSON.json((
        id = id, object = "text_completion", created = created, model = model,
        choices = [(index = 0, text = "",
                    finish_reason = result.finish_reason == "length" ? "length" : "stop")],
    )) * "\n\n")
    stream_write(http, "data: [DONE]\n\n")
    finish_stream(http)
    return nothing
end

function request_authorized(req, api_key::AbstractString)
    isempty(api_key) && return true
    authorization = try
        HTTP.header(req, "Authorization", "")
    catch
        ""
    end
    return authorization == "Bearer $(api_key)"
end

function handle_request(http, host::ModelHost; verbose::Bool = false,
                        api_key::AbstractString = "")
    req = http.message
    method = req.method
    path = request_path(req.target)
    # GET/HEAD requests have no body; reading the stream waits for one and
    # hangs health checks and model listings until the client times out.
    body = if method in ("POST", "PUT", "PATCH")
        try
            String(read(http))
        catch
            ""
        end
    else
        ""
    end
    try
        HTTP.closeread(http)
    catch
    end
    verbose && @info "request" method path

    if method == "OPTIONS"
        HTTP.setstatus(http, 204)
        write_headers(http, Pair{String,String}[])
        HTTP.startwrite(http)
        HTTP.closewrite(http)
        return nothing
    end

    if !(path in ("/", "/api/version")) && !request_authorized(req, api_key)
        return send_error(http, 401, "unauthorized";
                          headers = ["WWW-Authenticate" => "Bearer"])
    end

    try
        if method == "GET" && path == "/"
            return send_bytes(http, 200, "FlootyHub is running\n"; content_type = "text/plain; charset=utf-8")
        elseif method == "GET" && path == "/api/version"
            return send_json(http, 200, (version = HUB_VERSION,))
        elseif method == "GET" && path == "/api/tags"
            return send_json(http, 200, ollama_tags())
        elseif method == "GET" && path == "/api/ps"
            info = loaded_model_info(host; blocking = false)
            models = Vector{NamedTuple{(:name,:model,:size,:digest,:expires_at,:loading,:loading_model),Tuple{String,String,Int64,String,String,Bool,String}}}()
            if info !== nothing
                entry = model_entry(info.name)
                digest = "sha256:" * (entry === nothing ? "" : entry.sha256)
                push!(models, (name = info.name, model = info.name, size = info.size,
                               digest = digest, expires_at = now_rfc3339(),
                               loading = host.loading[],
                               loading_model = host.loading_name[]))
            end
            return send_json(http, 200, (models = models,
                                         loading = host.loading[],
                                         loading_model = host.loading_name[],
                                         slots = kv_cache_slots(),
                                         prefix_cache = prefix_cache_stats()))
        elseif method == "GET" && path == "/api/engines"
            snapshot = lock(host.lock) do
                [(name = e.name, n_ctx = e.n_ctx, last_used = e.last_used)
                 for e in values(host.engines)]
            end
            return send_json(http, 200, (engines = snapshot,))
        elseif method == "GET" && path == "/api/client-slots"
            return send_json(http, 200, slot_snapshot())
        elseif method == "GET" && path == "/api/model/slots"
            obj = try
                json_body(body)
            catch
                Dict{String,Any}()
            end
            name = as_string(json_get(obj, :model, ""))
            return send_json(http, 200, (
                slots = kv_cache_slots(; name = name),
                prefix_cache = prefix_cache_stats(),
                active = loaded_model_info(host; blocking = false),
            ))
        elseif method == "POST" && path == "/api/model/slots/restore"
            obj = json_body(body)
            key = as_string(json_get(obj, :key, ""))
            if isempty(key)
                name = as_string(json_get(obj, :model, ""))
                isempty(name) &&
                    return send_error(http, 400, "key or model is required")
                matches = [s for s in kv_cache_slots(; name = name) if get(s, "ready", false)]
                isempty(matches) &&
                    return send_error(http, 404, "no saved KV slot for '$name'")
                key = String(get(first(matches), "key", ""))
            end
            info = lock(host.lock) do
                engine = host.engine
                engine === nothing ? nothing : engine
            end
            info === nothing &&
                return send_error(http, 409, "no active model — load one before restoring a KV slot")
            ok = try
                lock(info.lock) do
                    load_kv_cache!(info.ctx, key)
                end
            catch err
                @debug "KV slot restore failed" key exception = err
                false
            end
            ok || return send_error(http, 500, "KV slot '$key' could not be restored")
            return send_json(http, 200, (success = true, key = key,
                                         slots = kv_cache_slots()))
        elseif method == "POST" && path == "/api/model/slots/delete"
            obj = try
                json_body(body)
            catch
                Dict{String,Any}()
            end
            key = as_string(json_get(obj, :key, ""))
            isempty(key) && return send_error(http, 400, "key is required")
            removed = delete_kv_slot!(key)
            return send_json(http, 200, (success = true, removed = removed,
                                         slots = kv_cache_slots()))
        elseif method == "POST" && path == "/api/model/load"
            obj = json_body(body)
            name = as_string(json_get(obj, :model, json_get(obj, :name, "")))
            isempty(name) && return send_error(http, 400, "model is required")
            info = try
                preload_model!(host, name)
            catch err
                return send_error(http, error_status(err), sprint(showerror, err))
            end
            info === nothing && return send_error(http, 404, "model '$(name)' not found")
            return send_json(http, 200, (success = true, model = name, loaded = info))
        elseif method == "POST" && path == "/api/model/unload"
            obj = try
                json_body(body)
            catch
                Dict{String,Any}()
            end
            save = as_bool(json_get(obj, :save, true))
            target = json_get(obj, :model, nothing)
            target === nothing || (target = as_string(target))
            unloaded = try
                unload_model!(host; save = save, name = target)
            catch err
                return send_error(http, 500, sprint(showerror, err))
            end
            return send_json(http, 200, (success = true, unloaded = unloaded,
                                         loaded = loaded_model_info(host; blocking = false)))
        elseif method == "GET" && path == "/api/gpu"
            return send_json(http, 200, _gpu_status(host))
        elseif method == "POST" && path == "/api/model/gpu-lease"
            obj = json_body(body)
            return send_json(http, 200, _model_gpu_lease!(host, obj))
        elseif method == "GET" && path == "/api/model/settings"
            return send_json(http, 200, (success = true, live = live_settings(),
                                         loaded = loaded_model_info(host; blocking = false)))
        elseif method == "POST" && path == "/api/model/settings"
            obj = json_body(body)
            live = set_live_settings!(obj)
            changed = engine_settings_changed(obj)
            reloaded = nothing
            reload_err = nothing
            if changed
                try
                    reloaded = reload_model!(host)
                catch err
                    reload_err = sprint(showerror, err)
                end
            end
            return send_json(http, 200, (success = reload_err === nothing,
                                         live = live, engine_changed = changed,
                                         reloaded = reloaded, error = reload_err))
        elseif method == "POST" && path == "/api/model/settings/reset"
            had_engine = engine_settings_changed(live_settings())
            live = clear_live_settings!()
            reloaded = nothing
            reload_err = nothing
            if had_engine
                try
                    reloaded = reload_model!(host)
                catch err
                    reload_err = sprint(showerror, err)
                end
            end
            return send_json(http, 200, (success = reload_err === nothing,
                                         live = live, reloaded = reloaded,
                                         error = reload_err))
        elseif method == "GET" && path == "/api/model/cache/stats"
            return send_json(http, 200, prefix_cache_stats())
        elseif method == "POST" && path == "/api/model/cache/clear"
            obj = try
                json_body(body)
            catch
                Dict{String,Any}()
            end
            name = as_string(json_get(obj, :model, ""))
            removed = try
                clear_kv_cache!(; name = name)
            catch err
                return send_error(http, 500, sprint(showerror, err))
            end
            return send_json(http, 200, (success = true, removed = removed,
                                         slots = kv_cache_slots()))
        elseif method == "POST" && path == "/api/show"
            obj = json_body(body)
            name = as_string(json_get(obj, :model, json_get(obj, :name, "")))
            entry = model_entry(name)
            entry === nothing && return send_error(http, 404, "model '$(name)' not found")
            loaded = loaded_model_info(host; blocking = false)
            effective_ctx = loaded !== nothing && loaded.name == name ? loaded.n_ctx :
                            (host.n_ctx > 0 ? host.n_ctx : 4096)
            metadata = model_metadata(entry)
            return send_json(http, 200, (
                modelfile = "",
                parameters = isempty(metadata.defaults) ? "" :
                             join(["$k=$v" for (k, v) in sort!(collect(metadata.defaults); by = first)], " "),
                template = metadata.template,
                details = ollama_details(entry),
                model_info = (general = (architecture = entry.family,
                                         parameter_count = entry.parameters),
                              context_length = effective_ctx),
            ))
        elseif method == "POST" && path == "/api/chat"
            return handle_ollama_chat(http, host, json_body(body))
        elseif method == "POST" && path == "/api/generate"
            return handle_ollama_generate(http, host, json_body(body))
        elseif method == "GET" && path == "/v1/models"
            return send_json(http, 200, openai_model_list())
        elseif method == "POST" && (path == "/v1/systemone" || path == "/api/systemone")
            return handle_systemone(http, host, json_body(body))
        elseif method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")
            return handle_openai_chat(http, host, json_body(body))
        elseif method == "POST" && (path == "/v1/completions" || path == "/completions")
            return handle_openai_completions(http, host, json_body(body))
        elseif method == "GET" && path == "/health"
            return send_json(http, 200, (status = "ok", pid = getpid()))
        else
            return send_error(http, 404, "unknown route: $(method) $(path)")
        end
    catch err
        verbose && @error "request failed" exception = (err, catch_backtrace())
        try
            send_error(http, error_status(err), sprint(showerror, err))
        catch
        end
        return nothing
    end
end

function serve_hub(host::ModelHost; hostname::AbstractString = default_host(),
                   port::Integer = default_port(), verbose::Bool = false,
                   named_port::Union{Nothing,AbstractString} = HUB_NAMED_PORT,
                   named_port_timeout::Real = NAMED_PORT_START_TIMEOUT,
                   idle_timeout::Real = 0,
                   api_key::AbstractString = "",
                   parent_pid::Integer = 0,
                   on_ready::Union{Nothing,Function} = nothing)
    api_key = strip(api_key)
    actual_port = choose_serve_port(hostname, port, named_port)
    try
        set_llamacpp_base_url!(openai_base_url(hostname == "0.0.0.0" ? "127.0.0.1" : String(hostname), actual_port))
    catch err
        @warn "Could not publish FlootyHub URL to FlootyStreams" exception = (err, catch_backtrace())
    end
    route_url = named_port === nothing ? nothing :
        register_named_port!(actual_port; name = named_port, timeout = named_port_timeout)
    handler = http -> handle_request(http, host; verbose = verbose, api_key = api_key)
    idle_stop = Ref(false)
    if parent_pid > 0 && Sys.isunix()
        # Core normally stops us with SIGINT. If Core is SIGKILLed there is no
        # cleanup hook on this side, so watch the parent and exit instead of
        # leaving an orphan Hub holding the port and models.
        @async begin
            while !idle_stop[]
                sleep(2.0)
                idle_stop[] && break
                if ccall(:kill, Cint, (Cint, Cint), parent_pid, 0) != 0
                    @warn "parent process exited; stopping FlootyHub"
                    exit(0)
                end
            end
        end
    end
    if idle_timeout > 0
        interval = clamp(idle_timeout / 2, 1.0, 30.0)
        @async begin
            while !idle_stop[]
                sleep(interval)
                idle_stop[] && break
                try
                    unload_idle!(host, idle_timeout)
                catch err
                    @warn "idle unload failed" exception = (err, catch_backtrace())
                end
            end
        end
    end
    write_hub_pid!()
    write_hub_port!(actual_port)
    try
        println("FlootyHub listening on http://$(hostname):$(actual_port)")
        route_url === nothing || println("  Named URL:       $(route_url)")
        println("  OpenAI base URL: $(openai_base_url(hostname, actual_port))")
        println("  Process ID:      $(getpid())")
        flush(stdout)
        server = HTTP.listen!(handler, String(hostname), actual_port; stream = true)
        on_ready === nothing || on_ready()
        try
            wait(server)
        finally
            close(server)
        end
    finally
        idle_stop[] = true
        named_port === nothing || unregister_named_port!(actual_port; name = named_port)
        clear_hub_pid!()
        clear_hub_port!()
    end
    return nothing
end
