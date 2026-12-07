const CORS_HEADERS = [
    "Access-Control-Allow-Origin" => "*",
    "Access-Control-Allow-Headers" => "Content-Type, Authorization",
    "Access-Control-Allow-Methods" => "GET, POST, OPTIONS",
]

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
    send_bytes(http, status, JSON3.write(obj); headers = headers)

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
    try
        flush(http.stream)
    catch
    end
    return nothing
end

function finish_stream(http)
    return nothing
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

function request_options(obj; openai::Bool = false)
    opts = json_get(obj, :options, nothing)
    source = opts === nothing ? obj : opts
    getopt(key, default) = begin
        v = json_get(source, key, nothing)
        v === nothing ? default : v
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
    return (
        max_tokens = max_tokens,
        temperature = temperature,
        top_p = top_p,
        top_k = top_k,
        min_p = min_p,
        repeat_penalty = repeat_penalty,
        frequency_penalty = Float64(getopt(:frequency_penalty, 0.0)),
        presence_penalty = Float64(getopt(:presence_penalty, 0.0)),
        seed = UInt32(seed_value & 0xffffffff),
        stop = as_stops(json_get(obj, :stop, nothing)),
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

function run_chat(host::ModelHost, model::AbstractString, messages;
                  on_token = nothing, opts = request_options((;)))
    lock(host.lock) do
        engine = host_engine!(host, model)
        prompt = chat_prompt(engine, messages)
        result = generate_text(engine, prompt; generation_kwargs(opts)..., on_token = on_token)
        touch!(host)
        return result
    end
end

function handle_ollama_chat(http, host::ModelHost, obj)
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed")
    messages = json_get(obj, :messages, nothing)
    messages === nothing && return send_error(http, 400, "messages is required")
    opts = request_options(obj)
    streaming = as_bool(json_get(obj, :stream, true))
    created = now_rfc3339()
    id = "chatcmpl-" * string(time_ns())

    if !streaming
        result = try
            run_chat(host, model, collect(messages); opts = opts)
        catch err
            return send_error(http, error_status(err), sprint(showerror, err))
        end
        return send_json(http, 200, (
            model = model,
            created_at = created,
            message = (role = "assistant", content = result.text),
            done = true,
            done_reason = result.finish_reason,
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
        run_chat(host, model, collect(messages); opts = opts, on_token = piece -> begin
            stream_write(http, JSON3.write((
                model = model,
                created_at = created,
                message = (role = "assistant", content = piece),
                done = false,
            )) * "\n")
        end)
    catch err
        stream_write(http, JSON3.write((error = sprint(showerror, err),)) * "\n")
        finish_stream(http)
        return nothing
    end
    stream_write(http, JSON3.write((
        model = model,
        created_at = now_rfc3339(),
        message = (role = "assistant", content = ""),
        done = true,
        done_reason = result.finish_reason,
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
            lock(host.lock) do
                engine = host_engine!(host, model)
                result = generate_text(engine, prompt; generation_kwargs(opts)...)
                touch!(host)
                result
            end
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
        lock(host.lock) do
            engine = host_engine!(host, model)
            generate_text(engine, prompt; generation_kwargs(opts)..., on_token = piece -> begin
                stream_write(http, JSON3.write((
                    model = model,
                    created_at = created,
                    response = piece,
                    done = false,
                )) * "\n")
            end)
        end
    catch err
        stream_write(http, JSON3.write((error = sprint(showerror, err),)) * "\n")
        finish_stream(http)
        return nothing
    end
    stream_write(http, JSON3.write((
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

function handle_openai_chat(http, host::ModelHost, obj)
    model = as_string(json_get(obj, :model, ""))
    isempty(model) && (model = default_model_name_choice(host))
    isempty(model) && return send_error(http, 400, "no models installed"; openai = true)
    messages = json_get(obj, :messages, nothing)
    messages === nothing && return send_error(http, 400, "messages is required"; openai = true)
    opts = request_options(obj; openai = true)
    streaming = as_bool(json_get(obj, :stream, false))
    created = floor(Int, time())
    id = "chatcmpl-" * string(time_ns())

    if !streaming
        result = try
            run_chat(host, model, collect(messages); opts = opts)
        catch err
            return send_error(http, error_status(err), sprint(showerror, err); openai = true)
        end
        return send_json(http, 200, (
            id = id,
            object = "chat.completion",
            created = created,
            model = model,
            choices = [(index = 0,
                        message = (role = "assistant", content = result.text),
                        finish_reason = result.finish_reason == "length" ? "length" : "stop")],
            usage = (prompt_tokens = result.prompt_tokens,
                     completion_tokens = result.eval_count,
                     total_tokens = result.prompt_tokens + result.eval_count),
        ))
    end

    start_stream(http, "text/event-stream")
    function sse(obj)
        stream_write(http, "data: " * JSON3.write(obj) * "\n\n")
    end
    sse((id = id, object = "chat.completion.chunk", created = created, model = model,
         choices = [(index = 0, delta = (role = "assistant",), finish_reason = nothing)]))
    result = try
        run_chat(host, model, collect(messages); opts = opts, on_token = piece -> begin
            sse((id = id, object = "chat.completion.chunk", created = created, model = model,
                 choices = [(index = 0, delta = (content = piece,), finish_reason = nothing)]))
        end)
    catch err
        sse((error = (message = sprint(showerror, err), type = "server_error"),))
        stream_write(http, "data: [DONE]\n\n")
        finish_stream(http)
        return nothing
    end
    sse((id = id, object = "chat.completion.chunk", created = created, model = model,
         choices = [(index = 0, delta = (;),
                     finish_reason = result.finish_reason == "length" ? "length" : "stop")]))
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
    streaming = as_bool(json_get(obj, :stream, false))
    created = floor(Int, time())
    id = "cmpl-" * string(time_ns())

    if !streaming
        result = try
            lock(host.lock) do
                engine = host_engine!(host, model)
                result = generate_text(engine, prompt; generation_kwargs(opts)...)
                touch!(host)
                result
            end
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
        lock(host.lock) do
            engine = host_engine!(host, model)
            result = generate_text(engine, prompt; generation_kwargs(opts)..., on_token = piece -> begin
                stream_write(http, "data: " * JSON3.write((
                    id = id, object = "text_completion", created = created, model = model,
                    choices = [(index = 0, text = piece, finish_reason = nothing)],
                )) * "\n\n")
            end)
            touch!(host)
            result
        end
    catch err
        stream_write(http, "data: " * JSON3.write((error = (message = sprint(showerror, err),),)) * "\n\n")
        stream_write(http, "data: [DONE]\n\n")
        finish_stream(http)
        return nothing
    end
    stream_write(http, "data: " * JSON3.write((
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
                                         loading_model = host.loading_name[]))
        elseif method == "POST" && path == "/api/show"
            obj = json_body(body)
            name = as_string(json_get(obj, :model, json_get(obj, :name, "")))
            entry = model_entry(name)
            entry === nothing && return send_error(http, 404, "model '$(name)' not found")
            loaded = loaded_model_info(host; blocking = false)
            effective_ctx = loaded !== nothing && loaded.name == name ? loaded.n_ctx :
                            (host.n_ctx > 0 ? host.n_ctx : 4096)
            return send_json(http, 200, (
                modelfile = "FROM $(entry.file)",
                parameters = "",
                template = "",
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
