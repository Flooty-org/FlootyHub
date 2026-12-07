using Dates

const _FLOOTYHUB_SERVER_PROCESS = Ref{Union{Nothing, Base.Process}}(nothing)

function _flootyhub_binary()
    ex = Sys.which("flootyhub")
    ex === nothing || return ex
    p = joinpath(homedir(), ".julia", "bin", "flootyhub")
    isfile(p) || error("flootyhub executable not found")
    return p
end

function _flootyhub_server_running!()
    isempty(hub_instances()) ? false : true
end

"""
    hub_instances(; timeout = 5) -> Vector{NamedTuple}

Every reachable FlootyHub on the candidate ports (NamedPorts route, persisted
serve port, then the default port). Used by `ps`/`stop`/auto-start so a stale
route or a leftover port file cannot hide a live server.
"""
function hub_instances(; timeout::Real = 5)
    ports = Int[]
    route = named_port_route()
    route === nothing || push!(ports, Int(route.port))
    hp = read_hub_port()
    hp === nothing || push!(ports, Int(hp))
    push!(ports, default_port())
    unique!(ports)

    out = NamedTuple{(:port, :pid, :url),Tuple{Int,Int,String}}[]
    for port in ports
        inst = hub_instance(port; timeout = timeout)
        inst === nothing || push!(out, inst)
    end
    return out
end

"""A single live Hub on `port`, or `nothing` (validated via `/health`)."""
function hub_instance(port::Integer; timeout::Real = 5)
    pid = running_hub_pid(port; timeout = timeout)
    pid > 0 || return nothing
    return (port = Int(port), pid = pid,
            url = openai_base_url("127.0.0.1", Int(port)))
end

"""
Drop a NamedPorts route / persisted port / pid file that points at a Hub that
is no longer reachable. Called after discovery so the next `ps` or `serve`
does not follow a dead endpoint.
"""
function clear_stale_hub_state!(instances = hub_instances())
    live = Set(Int(i.port) for i in instances)
    route = named_port_route()
    route_alive = route !== nothing && NamedPorts.is_process_alive(Int(route.pid))
    if route !== nothing && !(Int(route.port) in live) && !route_alive
        try
            NamedPorts.remove_route!(named_port_store(), HUB_NAMED_PORT)
        catch
        end
    end
    hp = read_hub_port()
    if hp !== nothing && !(Int(hp) in live) && !route_alive
        clear_hub_port!()
    end
    pid = read_hub_pid()
    if pid !== nothing && !NamedPorts.is_process_alive(Int(pid))
        try
            rm(hub_pid_file(); force = true)
        catch
        end
    end
    return instances
end

function ensure_flootyhub_server!()
    isempty(downloadedModels()) && return false
    _flootyhub_server_running!() && return true
    proc = _FLOOTYHUB_SERVER_PROCESS[]
    if proc !== nothing
        try
            process_running(proc) || (_FLOOTYHUB_SERVER_PROCESS[] = nothing)
        catch
            _FLOOTYHUB_SERVER_PROCESS[] = nothing
        end
    end
    if _FLOOTYHUB_SERVER_PROCESS[] === nothing
        bin = _flootyhub_binary()
        paths = ensure_hub!()
        log_path = joinpath(paths.logs, "flootyhub-launch.log")
        cmd = `$bin serve --host 127.0.0.1 --port $(default_port()) --ctx 8192 --gpu 99 --threads 4`
        try
            log = open(log_path, "w")
            try
                _FLOOTYHUB_SERVER_PROCESS[] =
                    run(pipeline(cmd, stdout = log, stderr = log); wait = false)
            finally
                close(log)
            end
        catch err
            @debug "FlootyHub server launch failed" exception = err
            return false
        end
    end
    for _ in 1:40
        _flootyhub_server_running!() && return true
        sleep(0.25)
    end
    return false
end

function hub_base_url()
    url = strip(get(ENV, "FLOOTYHUB_URL", ""))
    if !isempty(url)
        return resolve_named_port_url(url)
    end
    # Discovery validates `/health`; an old NamedPorts route or port file is
    # just a hint, never proof that the Hub is alive.
    instances = hub_instances()
    isempty(instances) && return ""
    clear_stale_hub_state!(instances)
    # Prefer the NamedPorts route when it is one of the live instances.
    route = named_port_route()
    if route !== nothing
        for inst in instances
            inst.port == Int(route.port) && return inst.url
        end
    end
    return instances[1].url
end

function hub_openai_url()
    base = String(hub_base_url())
    isempty(strip(base)) && return ""
    endswith(base, "/") && (base = chop(base))
    endswith(base, "/v1") || (base *= "/v1")
    return base
end

function hub_api_url(path::AbstractString)
    root = replace(hub_openai_url(), r"/v1/?$" => "")
    return root * (startswith(path, "/") ? String(path) : "/" * String(path))
end

function downloadedModels()
    registerWithFlooty!()
    models = Dict{String,String}()
    for entry in installed_models()
        path = model_path(entry)
        path === nothing || (models[entry.name] = path)
    end
    return models
end

function registerWithFlooty!()
    isdefined(Main, :Flooty) || return nothing
    flooty = getfield(Main, :Flooty)
    isdefined(flooty, :ProviderSpec) || return nothing
    spec = flooty.ProviderSpec(
        "FlootyHub (local)",
        hub_openai_url(),
        "",
        "llamacpp:",
        "",
        "thinking",
        4096,
        :llamacpp,
        "",
    )
    if isdefined(flooty, :KNOWN_PROVIDERS_LOCK)
        lock(flooty.KNOWN_PROVIDERS_LOCK) do
            flooty.KNOWN_PROVIDERS[:llamacpp] = spec
        end
    else
        flooty.KNOWN_PROVIDERS[:llamacpp] = spec
    end
    return spec
end

function __init__()
    registerWithFlooty!()
    try
        r = named_port_route()
        if r !== nothing
            set_llamacpp_base_url!(openai_base_url("127.0.0.1", r.port))
        end
    catch err
        @debug "FlootyHub __init__: could not publish base URL" exception = (err, catch_backtrace())
    end
end

function loaded_model_names()
    url = hub_api_url("/api/ps")
    try
        resp = HTTP.get(url; readtimeout = 5)
        obj = JSON.parse(String(resp.body); dicttype = Dict{String,Any})
        models = json_get(obj, :models, [])
        return [String(as_string(json_get(m, :name, ""))) for m in models]
    catch
        return String[]
    end
end

function hub_loading_status()
    url = hub_api_url("/api/ps")
    try
        resp = HTTP.get(url; readtimeout = 5)
        obj = JSON.parse(String(resp.body); dicttype = Dict{String,Any})
        return (loading = as_bool(json_get(obj, :loading, false)),
                model = String(as_string(json_get(obj, :loading_model, ""))))
    catch
        return (loading = false, model = "")
    end
end
