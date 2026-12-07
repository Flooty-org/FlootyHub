const USAGE = """
FlootyHub - an Ollama-style local model hub built on Julia artifacts

Usage:
  flootyhub pull <name> [--quant Q4_K_M] [--name NAME] [--revision REV] [--force]
  flootyhub list [--role ROLE] [--all] [--json]
  flootyhub show <name> [--json]
  flootyhub role <name> [ROLE...]
  flootyhub migrate [--pull]
  flootyhub rm <name>
  flootyhub run <name> [--ctx N] [--gpu N] [--system TEXT] [--temp T] [prompt...]
  flootyhub serve [--host HOST] [--port PORT] [--model NAME] [--ctx N] [--gpu N] [--threads N]
                  [--idle-unload SECONDS] [--no-kv-cache] [--api-key KEY] [--parent-pid PID]
                  [--named-port NAME] [--no-named-port] [--verbose]
  flootyhub ps [--port PORT] [--json]
  flootyhub stop [--port PORT]
  flootyhub restart [--host HOST] [--port PORT] [--model NAME] [serve options...]
  flootyhub remap [--name NAME] [--port PORT] [--pid PID]
  flootyhub resolve <name-or-repo[:quant]>
  flootyhub import <model.gguf|DIR> [--name NAME] [--mmproj FILE] [--draft FILE]
                           [--template FILE] [--repo REPO] [--revision REV]
  flootyhub scan DIR [--recursive] [--dry-run]
  flootyhub verify NAME | --all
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

struct CLIUsageError <: Exception
    msg::String
end

Base.showerror(io::IO, err::CLIUsageError) = print(io, err.msg)

function cli_int(raw::AbstractString, flag::AbstractString)
    value = tryparse(Int, raw)
    value === nothing && throw(CLIUsageError("invalid $(flag): $(raw)"))
    return value
end

function cli_float(raw::AbstractString, flag::AbstractString)
    value = tryparse(Float64, raw)
    value === nothing && throw(CLIUsageError("invalid $(flag): $(raw)"))
    return value
end

function print_progress(msg)
    println(stderr, "  ", msg)
    return nothing
end

model_roles(entry::ModelEntry) = isempty(entry.roles) ? ["chat"] : entry.roles

function print_model_table(entries; show_missing::Bool = false)
    isempty(entries) && (println("no models installed"); return)
    rows = [(e.name, e.quant, human_bytes(e.size),
             isempty(e.repo) ? e.file : e.repo, model_roles(e),
             model_available(e)) for e in entries]
    w1 = max(4, maximum(length(r[1]) for r in rows))
    w2 = max(5, maximum(length(r[2]) for r in rows))
    w3 = max(4, maximum(length(r[3]) for r in rows))
    roles = sort!(unique!(vcat(["chat"], reduce(vcat, [r[5] for r in rows]))))
    for role in roles
        group = [r for r in rows if role in r[5]]
        isempty(group) && continue
        println(uppercasefirst(role), " models:")
        println("  " * rpad("NAME", w1), "  ", rpad("QUANT", w2), "  ",
                rpad("SIZE", w3), "  REPO", show_missing ? "  STATE" : "")
        for r in group
            state = show_missing ? (r[6] ? "  installed" : "  MISSING") : ""
            println("  " * rpad(r[1], w1), "  ", rpad(r[2], w2), "  ",
                    rpad(r[3], w3), "  ", r[4], state)
        end
        role == last(roles) || println()
    end
    return nothing
end

function cmd_pull(args)
    quant = something(take_opt!(args, "--quant", "-q"), "")
    name = something(take_opt!(args, "--name", "-n"), "")
    revision = something(take_opt!(args, "--revision"), "")
    force = take_flag!(args, "--force", "-f")
    length(args) == 1 || (println(stderr, "usage: flootyhub pull <name> [--quant Q4_K_M] [--revision REV]"); return 1)
    entry = pull_model(args[1]; quant = quant, name = name, revision = revision,
                       force = force, progress = print_progress)
    println("$(entry.name)  $(entry.quant)  $(human_bytes(entry.size))")
    return 0
end

function cmd_list(args)
    as_json = take_flag!(args, "--json")
    all = take_flag!(args, "--all")
    role = take_opt!(args, "--role")
    isempty(args) ||
        (println(stderr, "usage: flootyhub list [--role ROLE] [--all] [--json]"); return 1)
    entries = all ? installed_models() : available_models()
    role === nothing || (entries = [e for e in entries if role in model_roles(e)])
    if as_json
        records = [model_record(e; installed = model_available(e),
                                path = something(model_path(e), "")) for e in entries]
        println(JSON.json((models = records,)))
    else
        print_model_table(entries; show_missing = all)
    end
    return 0
end

function cmd_role(args)
    isempty(args) && (println(stderr, "usage: flootyhub role <name> [ROLE...]"); return 1)
    entry = model_entry(args[1])
    entry === nothing && (println(stderr, "model '$(args[1])' not found"); return 1)
    roles = String[String(r) for r in args[2:end]]
    if isempty(roles)
        println(join(model_roles(entry), " "))
        return 0
    end
    allowed = Set(["chat", "decision", "speech", "vision", "embedding"])
    unknown = [r for r in roles if !(lowercase(r) in allowed)]
    isempty(unknown) ||
        (println(stderr, "unknown role(s): $(join(unknown, ", ")); allowed: " *
                        join(sort!(collect(allowed)), ", ")); return 1)
    entry.roles = unique!(lowercase.(roles))
    register_model!(entry)
    println("$(entry.name): ", join(entry.roles, " "))
    return 0
end

function cmd_show(args)
    as_json = take_flag!(args, "--json")
    length(args) == 1 || (println(stderr, "usage: flootyhub show <name>"); return 1)
    entry = model_entry(args[1])
    entry === nothing && (println(stderr, "model '$(args[1])' not found"); return 1)
    installed = model_available(entry)
    path = something(model_path(entry), "")
    record = model_record(entry; installed = installed, path = path)
    if as_json
        println(JSON.json(record))
    else
        for key in (:name, :repo, :revision, :file, :quant, :size, :sha256, :tree,
                    :artifact_file, :metadata_file, :mmproj_file, :draft_file,
                    :template_file, :family, :parameters, :system, :created_at,
                    :source, :path, :installed)
            println(rpad(string(key), 14), " ", getproperty(record, key))
        end
    end
    return 0
end

function cmd_migrate(args)
    pull_missing = take_flag!(args, "--pull")
    isempty(args) ||
        (println(stderr, "usage: flootyhub migrate [--pull]"); return 1)
    result = migrate_model_storage!(; pull_missing = pull_missing,
                                    progress = print_progress)
    println("migrated=$(result.migrated) repaired=$(result.repaired) " *
            "missing=$(result.missing) failed=$(result.failed)")
    return result.failed == 0 ? 0 : 1
end

function cmd_rm(args)
    length(args) == 1 || (println(stderr, "usage: flootyhub rm <name>"); return 1)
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
    ctx = cli_int(something(take_opt!(args, "--ctx", "-c"), "0"), "--ctx")
    gpu = cli_int(something(take_opt!(args, "--gpu", "-g"), "99"), "--gpu")
    temp = cli_float(something(take_opt!(args, "--temp"), "0.8"), "--temp")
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
    port_arg = take_opt!(args, "--port")
    port = cli_int(something(port_arg, string(default_port())), "--port")
    model = something(take_opt!(args, "--model", "-m"), "")
    ctx = cli_int(something(take_opt!(args, "--ctx"), "0"), "--ctx")
    gpu = cli_int(something(take_opt!(args, "--gpu"), "99"), "--gpu")
    threads = cli_int(something(take_opt!(args, "--threads"), "4"), "--threads")
    idle_timeout = cli_float(something(take_opt!(args, "--idle-unload"), "0"), "--idle-unload")
    idle_timeout < 0 && (println(stderr, "invalid --idle-unload: $(idle_timeout)"); return 1)
    cache_enabled = !take_flag!(args, "--no-kv-cache")
    api_key = strip(something(take_opt!(args, "--api-key"), ""))
    parent_pid = cli_int(something(take_opt!(args, "--parent-pid"), "0"), "--parent-pid")
    parent_pid < 0 && (println(stderr, "invalid --parent-pid: $(parent_pid)"); return 1)
    named = take_opt!(args, "--named-port")
    no_named = take_flag!(args, "--no-named-port")
    verbose = take_flag!(args, "--verbose", "-v")
    isempty(args) ||
        (println(stderr, "unknown serve argument(s): $(join(args, " "))"); return 1)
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
    existing = running_hub_pid(port)
    if existing > 0
        println(stderr, "FlootyHub is already running at " *
                        openai_base_url(host, port) *
                        " (pid $(existing)); use `flootyhub stop` or `restart`")
        return 1
    end
    if port_arg === nothing
        live = hub_instances()
        if !isempty(live)
            inst = live[1]
            println(stderr, "FlootyHub is already running at $(inst.url) (pid $(inst.pid)); " *
                            "use `flootyhub ps`, `stop`, or `restart` (or pass --port to " *
                            "start a second instance explicitly)")
            return 1
        end
    end
    mh = ModelHost(; n_ctx = ctx, n_gpu_layers = gpu, n_threads = threads,
                   cache_enabled = cache_enabled)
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
    serve_hub(mh; hostname = host, port = port, verbose = verbose,
              named_port = named_port, idle_timeout = idle_timeout,
              api_key = api_key, parent_pid = parent_pid)
    return 0
end

function hub_instance_models(url::AbstractString)
    root = replace(String(url), r"/v1/?$" => "")
    resp = HTTP.get(root * "/api/ps"; readtimeout = 10)
    obj = JSON.parse(String(resp.body); dicttype = Dict{String,Any})
    return json_get(obj, :models, [])
end

function cmd_ps(args)
    as_json = take_flag!(args, "--json")
    port_arg = take_opt!(args, "--port")
    isempty(args) ||
        (println(stderr, "usage: flootyhub ps [--port PORT] [--json]"); return 1)
    port = port_arg === nothing ? nothing : tryparse(Int, port_arg)
    port_arg !== nothing && port === nothing &&
        (println(stderr, "invalid --port"); return 1)

    instances = port === nothing ? hub_instances() :
                (inst = hub_instance(port);
                 inst === nothing ? NamedTuple{(:port, :pid, :url),Tuple{Int,Int,String}}[] :
                                    [inst])
    clear_stale_hub_state!(instances)

    if isempty(instances)
        println(port === nothing ? "FlootyHub server is not running" :
                "FlootyHub server is not running on port $(port)")
        return 1
    end

    rows = NamedTuple[]
    for inst in instances
        models = try
            hub_instance_models(inst.url)
        catch err
            push!(rows, (url = inst.url, pid = inst.pid,
                         error = sprint(showerror, err), models = nothing))
            continue
        end
        push!(rows, (url = inst.url, pid = inst.pid, error = nothing,
                     models = [(name = as_string(json_get(m, :name, "")),
                                size = as_int(json_get(m, :size, 0)),
                                model = as_string(json_get(m, :model, "")))
                               for m in models]))
    end

    if as_json
        println(JSON.json((instances = rows,)))
        return 0
    end
    for row in rows
        println("FlootyHub running at $(row.url) (pid $(row.pid))")
        if row.error !== nothing
            println("  /api/ps failed: $(row.error)")
        elseif isempty(row.models)
            println("  no models loaded")
        else
            for m in row.models
                println("  ", rpad(m.name, 32), " ", human_bytes(m.size))
            end
        end
    end
    return 0
end

function cmd_stop(args)
    port_arg = take_opt!(args, "--port")
    isempty(args) ||
        (println(stderr, "usage: flootyhub stop [--port PORT]"); return 1)
    port = port_arg === nothing ? nothing : tryparse(Int, port_arg)
    port_arg !== nothing && port === nothing &&
        (println(stderr, "invalid --port"); return 1)
    stopped = stop_hub(; port = port)
    stopped && (println("FlootyHub stopped"); return 0)
    println(port === nothing ? "no running FlootyHub server" :
            "no running FlootyHub server on port $(port)")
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
    revision = something(take_opt!(args, "--revision"), "")
    length(args) == 1 || (println(stderr, "usage: flootyhub resolve <name-or-repo[:quant]> [--revision REV]"); return 1)
    repo, tag = split_model_spec(args[1])
    files = hf_files(repo; revision = revision)
    requested = isempty(tag) ? "" : tag
    file = select_hf_file(files, requested)
    file === nothing && (println(stderr, "no GGUF file found for $(repo)"); return 1)
    quant = quant_from_filename(basename(file.filename))
    println("repo:  ", repo)
    println("revision: ", isempty(revision) ? "main" : revision)
    println("file:  ", file.filename)
    println("quant: ", quant)
    println("size:  ", human_bytes(file.size))
    return 0
end

function cmd_import(args)
    name = something(take_opt!(args, "--name", "-n"), "")
    mmproj = something(take_opt!(args, "--mmproj"), "")
    draft = something(take_opt!(args, "--draft"), "")
    template = something(take_opt!(args, "--template"), "")
    repo = something(take_opt!(args, "--repo"), "")
    revision = something(take_opt!(args, "--revision"), "")
    length(args) == 1 ||
        (println(stderr, "usage: flootyhub import <model.gguf|DIR> [--name NAME] [--mmproj FILE] [--draft FILE] [--template FILE] [--repo REPO] [--revision REV]"); return 1)
    entry = import_model!(args[1]; name = name, progress = print_progress,
                          mmproj = mmproj, draft = draft, template = template,
                          repo = repo, revision = revision)
    println("$(entry.name)  $(entry.quant)  $(human_bytes(entry.size))")
    return 0
end

function cmd_aliases(args)
    isempty(args) || (println(stderr, "usage: flootyhub aliases"); return 1)
    aliases = load_aliases()
    for name in sort!(collect(keys(aliases)))
        println(rpad(name, 20), " -> ", aliases[name])
    end
    return 0
end

function cmd_scan(args)
    recursive = take_flag!(args, "--recursive", "-r")
    dry_run = take_flag!(args, "--dry-run")
    isempty(args) || length(args) == 1 ||
        (println(stderr, "usage: flootyhub scan DIR [--recursive] [--dry-run]"); return 1)
    isempty(args) && (println(stderr, "usage: flootyhub scan DIR [--recursive] [--dry-run]"); return 1)
    result = scan_models!(args[1]; recursive = recursive, dry_run = dry_run,
                          progress = print_progress)
    println("imported=$(result.imported) skipped=$(result.skipped) failed=$(result.failed)")
    return result.failed == 0 ? 0 : 1
end

function cmd_verify(args)
    all = take_flag!(args, "--all", "-a")
    isempty(args) || length(args) == 1 ||
        (println(stderr, "usage: flootyhub verify NAME | --all"); return 1)
    entries = all ? installed_models() :
        begin
            isempty(args) && (println(stderr, "usage: flootyhub verify NAME | --all"); return 1)
            entry = model_entry(args[1])
            entry === nothing && (println(stderr, "model '$(args[1])' not found"); return 1)
            [entry]
        end
    bad = 0
    for entry in entries
        status = verify_model!(entry)
        println("$(entry.name): $(status)")
        status in (:stale, :missing) && (bad += 1)
    end
    return bad == 0 ? 0 : 1
end

function cmd_gc(args)
    isempty(args) || (println(stderr, "usage: flootyhub gc"); return 1)
    removed = clean_tmp!()
    println("removed $(removed) temporary entries")
    return 0
end

function run_cli(args::Vector{String})
    try
        return _run_cli(args)
    catch err
        err isa CLIUsageError || rethrow()
        println(stderr, sprint(showerror, err))
        return 1
    end
end

function _run_cli(args::Vector{String})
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
    elseif command == "role"
        return cmd_role(rest)
    elseif command == "show"
        return cmd_show(rest)
    elseif command == "migrate"
        return cmd_migrate(rest)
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
    elseif command == "scan"
        return cmd_scan(rest)
    elseif command == "verify"
        return cmd_verify(rest)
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
