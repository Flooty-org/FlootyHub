const USAGE = """
FlootyHub - an Ollama-style local model hub built on Julia artifacts

Usage:
  flootyhub pull <name> [--quant Q4_K_M] [--name NAME] [--force]
  flootyhub list [--json]
  flootyhub show <name> [--json]
  flootyhub rm <name>
  flootyhub run <name> [--ctx N] [--gpu N] [--system TEXT] [--temp T] [prompt...]
  flootyhub serve [--host HOST] [--port PORT] [--model NAME] [--ctx N] [--gpu N] [--threads N]
                  [--named-port NAME] [--no-named-port]
  flootyhub ps
  flootyhub stop
  flootyhub restart [--host HOST] [--port PORT] [--model NAME] [serve options...]
  flootyhub remap [--name NAME] [--port PORT] [--pid PID]
  flootyhub resolve <name-or-repo[:quant]>
  flootyhub import <model.gguf> [--name NAME]
  flootyhub aliases
  flootyhub gc
  flootyhub version
"""

function take_opt!(args::Vector{String}, names::Vararg{String})
    i = 1
    while i <= length(args)
        a = args[i]
        for n in names
            if a == n
                i < length(args) || error("missing value for $(n)")
                value = args[i + 1]
                deleteat!(args, i:i + 1)
                return value
            elseif startswith(a, n * "=")
                value = split(a, "="; limit = 2)[2]
                deleteat!(args, i)
                return value
            end
        end
        i += 1
    end
    return nothing
end

function take_flag!(args::Vector{String}, names::Vararg{String})
    i = 1
    while i <= length(args)
        if args[i] in names
            deleteat!(args, i)
            return true
        end
        i += 1
    end
    return false
end

function print_progress(msg)
    println(stderr, "  ", msg)
    return nothing
end

function print_model_table(entries)
    isempty(entries) && (println("no models installed"); return)
    rows = [(e.name, e.quant, human_bytes(e.size),
             isempty(e.repo) ? e.file : e.repo) for e in entries]
    w1 = max(4, maximum(length(r[1]) for r in rows))
    w2 = max(5, maximum(length(r[2]) for r in rows))
    w3 = max(4, maximum(length(r[3]) for r in rows))
    println(rpad("NAME", w1), "  ", rpad("QUANT", w2), "  ", rpad("SIZE", w3), "  REPO")
    for r in rows
        println(rpad(r[1], w1), "  ", rpad(r[2], w2), "  ", rpad(r[3], w3), "  ", r[4])
    end
    return nothing
end

function cmd_pull(args)
    quant = something(take_opt!(args, "--quant", "-q"), "")
    name = something(take_opt!(args, "--name", "-n"), "")
    force = take_flag!(args, "--force", "-f")
    isempty(args) && (println(stderr, "usage: flootyhub pull <name> [--quant Q4_K_M]"); return 1)
    entry = pull_model(args[1]; quant = quant, name = name, force = force,
                       progress = print_progress)
    println("$(entry.name)  $(entry.quant)  $(human_bytes(entry.size))")
    return 0
end

function cmd_list(args)
    as_json = take_flag!(args, "--json")
    entries = installed_models()
    if as_json
        println(JSON3.write((models = entries,)))
    else
        print_model_table(entries)
    end
    return 0
end

function cmd_show(args)
    as_json = take_flag!(args, "--json")
    isempty(args) && (println(stderr, "usage: flootyhub show <name>"); return 1)
    entry = model_entry(args[1])
    entry === nothing && (println(stderr, "model '$(args[1])' not found"); return 1)
    installed = model_available(entry)
    path = something(model_path(entry), "")
    record = model_record(entry; installed = installed, path = path)
    if as_json
        println(JSON3.write(record))
    else
        for key in (:name, :repo, :file, :quant, :size, :sha256, :tree,
                    :family, :parameters, :created_at, :source, :path, :installed)
            println(rpad(string(key), 12), " ", getproperty(record, key))
        end
    end
    return 0
end

function cmd_rm(args)
    isempty(args) && (println(stderr, "usage: flootyhub rm <name>"); return 1)
    remove_model!(args[1]) || (println(stderr, "model '$(args[1])' not found"); return 1)
    println("removed $(args[1])")
    return 0
end

function interactive_chat(engine; system_prompt = "", temperature = 0.8)
    messages = Dict{String,Any}[]
    isempty(system_prompt) || push!(messages, Dict("role" => "system", "content" => system_prompt))
    println("Chatting with $(engine.name). Type /exit to quit, /clear to reset.")
    while true
        print(">>> ")
        flush(stdout)
        line = try
            readline(stdin)
        catch
            break
        end
        line === nothing && break
        text = strip(line)
        isempty(text) && continue
        text == "/exit" || text == "/quit" && break
        if text == "/clear"
            empty!(messages)
            isempty(system_prompt) || push!(messages, Dict("role" => "system", "content" => system_prompt))
            println("(context cleared)")
            continue
        end
        push!(messages, Dict("role" => "user", "content" => text))
        print("assistant> ")
        flush(stdout)
        result = run_chat(ModelHost(), engine.name, messages; opts = request_options(
            Dict("options" => Dict("temperature" => temperature,
                                   "num_predict" => 512))),
            on_token = piece -> (print(stdout, piece); flush(stdout)))
        println()
        push!(messages, Dict("role" => "assistant", "content" => result.text))
    end
    return 0
end

function cmd_run(args)
    ctx = parse(Int, something(take_opt!(args, "--ctx", "-c"), "0"))
    gpu = parse(Int, something(take_opt!(args, "--gpu", "-g"), "99"))
    temp = parse(Float64, something(take_opt!(args, "--temp"), "0.8"))
    quant = something(take_opt!(args, "--quant", "-q"), "")
    system_prompt = something(take_opt!(args, "--system", "-s"), "")
    isempty(args) && (println(stderr, "usage: flootyhub run <name> [prompt...] [--quant Q]"); return 1)
    name = args[1]
    prompt = join(args[2:end], " ")
    entry = isfile(name) ? import_model!(name; progress = print_progress) :
            model_entry(name)
    if entry === nothing
        println(stderr, "model '$(name)' not found; pulling...")
        entry = pull_model(name; quant = quant, progress = print_progress)
    end
    engine = Engine(entry; n_ctx = ctx, n_gpu_layers = gpu)
    try
        if isempty(prompt)
            if isinteractive() && isopen(stdin) && Base.isatty(stdin)
                return interactive_chat(engine; system_prompt, temperature = temp)
            end
            prompt = read(stdin, String)
        end
        messages = Dict{String,Any}[]
        isempty(system_prompt) || push!(messages, Dict("role" => "system", "content" => system_prompt))
        push!(messages, Dict("role" => "user", "content" => prompt))
        host = ModelHost()
        host.engine = engine
        result = run_chat(host, entry.name, messages; opts = request_options(
            Dict("options" => Dict("temperature" => temp, "num_predict" => 512))),
            on_token = piece -> (print(stdout, piece); flush(stdout)))
        println()
        return 0
    finally
        engine === nothing || close_engine!(engine)
    end
end

function cmd_serve(args)
    host = something(take_opt!(args, "--host"), default_host())
    port = parse(Int, something(take_opt!(args, "--port"), string(default_port())))
    model = something(take_opt!(args, "--model", "-m"), "")
    ctx = parse(Int, something(take_opt!(args, "--ctx"), "0"))
    gpu = parse(Int, something(take_opt!(args, "--gpu"), "99"))
    threads = parse(Int, something(take_opt!(args, "--threads"), "4"))
    named = take_opt!(args, "--named-port")
    no_named = take_flag!(args, "--no-named-port")
    verbose = take_flag!(args, "--verbose", "-v")
    # Named-ports is a localhost-only convenience; auto-disable it when serving
    # on a non-loopback host (e.g. a remote Linux box) so a stray local proxy
    # is never relied on.
    remote = host != "127.0.0.1" && host != "localhost" && host != "::1"
    no_named = no_named || remote
    named_port = if no_named || (named !== nothing && lower(named) in ("none", "off", "false"))
        nothing
    else
        something(named, HUB_NAMED_PORT)
    end
    mh = ModelHost(; n_ctx = ctx, n_gpu_layers = gpu, n_threads = threads)
    if !isempty(model) && isfile(model)
        imported = import_model!(model; progress = print_progress)
        model = imported.name
    end
    if !isempty(model)
        try
            lock(mh.lock) do
                host_engine!(mh, model)
            end
        catch err
            println(stderr, sprint(showerror, err))
            return 1
        end
    end
    serve_hub(mh; hostname = host, port = port, verbose = verbose, named_port = named_port)
    return 0
end

function cmd_ps(_args)
    url = hub_api_url("/api/ps")
    try
        resp = HTTP.get(url; readtimeout = 2)
        obj = JSON3.read(String(resp.body))
        models = json_get(obj, :models, [])
        isempty(models) && (println("no models loaded"); return 0)
        for m in models
            println(rpad(as_string(json_get(m, :name, "")), 32), " ",
                    human_bytes(as_int(json_get(m, :size, 0))))
        end
        return 0
    catch
        println("FlootyHub server is not running at $(url)")
        return 1
    end
end

function cmd_stop(_args)
    stop_hub() && (println("FlootyHub stopped"); return 0)
    println("no running FlootyHub server")
    return 1
end

function cmd_restart(args)
    stop_hub()
    return cmd_serve(args)
end

function cmd_remap(args)
    name = something(take_opt!(args, "--name"), HUB_NAMED_PORT)
    port_arg = take_opt!(args, "--port")
    pid_arg = take_opt!(args, "--pid")
    isempty(args) || (println(stderr, "usage: flootyhub remap [--name NAME] [--port PORT] [--pid PID]"); return 1)
    port = 0
    if port_arg !== nothing
        port = tryparse(Int, port_arg)
        (port === nothing || port <= 0) && (println(stderr, "invalid --port"); return 1)
    end
    if port == 0
        route = named_port_route(name)
        route === nothing || (port = route.port)
    end
    if port == 0
        println(stderr, "no NamedPorts route for '$(name)'; pass --port")
        return 1
    end
    pid = 0
    if pid_arg !== nothing
        pid = tryparse(Int, pid_arg)
        (pid === nothing || pid <= 0) && (println(stderr, "invalid --pid"); return 1)
    end
    if pid == 0
        route = named_port_route(name)
        if route !== nothing && route.port == port && NamedPorts.is_process_alive(route.pid)
            pid = route.pid
        else
            pid = running_hub_pid(port)
        end
        pid <= 0 && (pid = getpid())
    end
    url = remap_named_port!(port; name = name, pid = pid)
    url === nothing && return 1
    println("mapped $(name) -> 127.0.0.1:$(port)")
    println("  Named URL: $(url)")
    NamedPorts.is_proxy_running() ||
        println("  (NamedPorts proxy is not running; start it to use the named URL)")
    return 0
end

function cmd_resolve(args)
    isempty(args) && (println(stderr, "usage: flootyhub resolve <name-or-repo[:quant]"); return 1)
    repo, tag = split_model_spec(args[1])
    files = hf_files(repo)
    requested = isempty(tag) ? "" : tag
    file = select_hf_file(files, requested)
    file === nothing && (println(stderr, "no GGUF file found for $(repo)"); return 1)
    quant = quant_from_filename(basename(file.filename))
    println("repo:  ", repo)
    println("file:  ", file.filename)
    println("quant: ", quant)
    println("size:  ", human_bytes(file.size))
    return 0
end

function cmd_import(args)
    name = something(take_opt!(args, "--name", "-n"), "")
    isempty(args) && (println(stderr, "usage: flootyhub import <model.gguf> [--name NAME]"); return 1)
    entry = import_model!(args[1]; name = name, progress = print_progress)
    println("$(entry.name)  $(entry.quant)  $(human_bytes(entry.size))")
    return 0
end

function cmd_aliases(_args)
    aliases = load_aliases()
    for name in sort!(collect(keys(aliases)))
        println(rpad(name, 20), " -> ", aliases[name])
    end
    return 0
end

function cmd_gc(_args)
    removed = clean_tmp!()
    println("removed $(removed) temporary entries")
    return 0
end

function run_cli(args::Vector{String})
    isempty(args) && (print(stdout, USAGE); return 0)
    command = args[1]
    rest = args[2:end]
    if command in ("help", "-h", "--help")
        print(stdout, USAGE)
        return 0
    elseif command in ("version", "-V", "--version")
        println("flootyhub $(HUB_VERSION)")
        return 0
    elseif command == "pull"
        return cmd_pull(rest)
    elseif command in ("ls", "list")
        return cmd_list(rest)
    elseif command == "show"
        return cmd_show(rest)
    elseif command in ("rm", "remove")
        return cmd_rm(rest)
    elseif command == "run"
        return cmd_run(rest)
    elseif command == "serve"
        return cmd_serve(rest)
    elseif command in ("stop", "shutdown")
        return cmd_stop(rest)
    elseif command == "restart"
        return cmd_restart(rest)
    elseif command in ("remap", "map")
        return cmd_remap(rest)
    elseif command == "ps"
        return cmd_ps(rest)
    elseif command == "resolve"
        return cmd_resolve(rest)
    elseif command == "import"
        return cmd_import(rest)
    elseif command == "aliases"
        return cmd_aliases(rest)
    elseif command == "gc"
        return cmd_gc(rest)
    else
        println(stderr, "unknown command: $(command)")
        print(stderr, USAGE)
        return 1
    end
end

function (@main)(args)
    code = try
        run_cli(String[String(a) for a in args])
    catch err
        println(stderr, "error: ", sprint(showerror, err))
        1
    end
    code == 0 || Base.exit(code)
    return nothing
end
