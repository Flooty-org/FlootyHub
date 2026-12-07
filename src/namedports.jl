const HUB_NAMED_PORT = "flootyhub"
const NAMED_PORT_START_TIMEOUT = 5.0

named_port_host(name::AbstractString = HUB_NAMED_PORT) = "$(name).localhost"

named_port_url(name::AbstractString = HUB_NAMED_PORT;
               proxy_port::Integer = NamedPorts.DEFAULT_PROXY_PORT) =
    "http://$(named_port_host(name)):$(Int(proxy_port))"

function named_port_store()
    state_dir = NamedPorts.resolve_state_dir(NamedPorts.DEFAULT_PROXY_PORT)
    NamedPorts.ensure_state_dir(state_dir)
    return NamedPorts.RouteStore(state_dir)
end

function named_port_route(name::AbstractString = HUB_NAMED_PORT)
    try
        store = named_port_store()
        route = NamedPorts.get_route(store, String(name))
        route === nothing || return route
    catch err
        @warn "Could not read NamedPorts route" name exception = (err, catch_backtrace())
    end
    return nothing
end

function ensure_namedports_proxy(; timeout::Real = NAMED_PORT_START_TIMEOUT)
    NamedPorts.is_proxy_running() && return true
    try
        @async NamedPorts.start_proxy()
        deadline = time() + timeout
        while time() < deadline
            NamedPorts.is_proxy_running() && return true
            sleep(0.1)
        end
    catch err
        @warn "Could not start NamedPorts proxy" exception = (err, catch_backtrace())
    end
    return NamedPorts.is_proxy_running()
end

function remap_named_port!(port::Integer;
                           name::AbstractString = HUB_NAMED_PORT,
                           pid::Integer = getpid())
    try
        store = named_port_store()
        NamedPorts.add_route!(store, String(name), Int(port), Int(pid))
        return named_port_url(name)
    catch err
        @warn "Could not remap NamedPorts route" name port exception = (err, catch_backtrace())
        return nothing
    end
end

function register_named_port!(port::Integer;
                              name::AbstractString = HUB_NAMED_PORT,
                              timeout::Real = NAMED_PORT_START_TIMEOUT)
    ensure_namedports_proxy(; timeout = timeout) || return nothing
    return remap_named_port!(port; name = name, pid = getpid())
end

function unregister_named_port!(port::Integer; name::AbstractString = HUB_NAMED_PORT)
    route = named_port_route(name)
    route === nothing && return nothing
    route.pid == getpid() || return nothing
    route.port == Int(port) || return nothing
    try
        NamedPorts.remove_route!(named_port_store(), String(name))
    catch err
        @warn "Could not remove NamedPorts route" name exception = (err, catch_backtrace())
    end
    return nothing
end

function resolve_named_port_url(url::AbstractString)
    m = match(r"^(https?://)([^/:]+)(:\d+)?(.*)$", String(url))
    m === nothing && return String(url)
    host = m.captures[2]
    endswith(host, ".localhost") || return String(url)
    name = host[1:end - length(".localhost")]
    route = named_port_route(name)
    route === nothing && return String(url)
    return string(m.captures[1], "127.0.0.1:", route.port, m.captures[4])
end

function choose_serve_port(hostname::AbstractString, port::Integer,
                           named_port::Union{Nothing,AbstractString})
    requested = Int(port)
    named_port === nothing && return requested
    ensure_namedports_proxy() || return requested
    NamedPorts.is_port_available(requested) && return requested
    alternatives = NamedPorts.find_free_port(NamedPorts.MIN_APP_PORT, NamedPorts.MAX_APP_PORT)
    @warn "Port $(requested) is unavailable; using $(alternatives) instead" named_url = named_port_url(named_port)
    return alternatives
end

function running_hub_pid(port::Integer; timeout::Real = 5)
    try
        resp = HTTP.get("http://127.0.0.1:$(Int(port))/health"; readtimeout = timeout)
        obj = JSON.parse(String(resp.body); dicttype = Dict{String,Any})
        as_string(json_get(obj, :status, "")) == "ok" || return 0
        return as_int(json_get(obj, :pid, 0))
    catch
        return 0
    end
end

function hub_pid_file()
    ensure_hub!()
    return joinpath(hub_home(), "flootyhub.pid")
end

function write_hub_pid!()
    atomic_write(hub_pid_file(), string(getpid()))
    return getpid()
end

function hub_port_file()
    ensure_hub!()
    return joinpath(hub_home(), "flootyhub.port")
end

function write_hub_port!(port::Integer)
    atomic_write(hub_port_file(), string(port))
    return port
end

function read_hub_port()
    path = hub_port_file()
    isfile(path) || return nothing
    p = tryparse(Int, strip(read(path, String)))
    return p
end

function clear_hub_port!()
    path = hub_port_file()
    isfile(path) || return nothing
    try
        rm(path; force = true)
    catch
    end
    return nothing
end

function read_hub_pid()
    path = hub_pid_file()
    isfile(path) || return nothing
    pid = tryparse(Int, strip(read(path, String)))
    return pid
end

function clear_hub_pid!(pid::Integer = getpid())
    path = hub_pid_file()
    isfile(path) || return nothing
    try
        tryparse(Int, strip(read(path, String))) == Int(pid) && rm(path; force = true)
        clear_hub_port!()
    catch
    end
    return nothing
end

function _stop_hub_pid(pid::Integer; timeout::Real)
    pid = Int(pid)
    pid == getpid() && return false
    NamedPorts.is_process_alive(pid) || return false
    try
        ccall(:kill, Cint, (Cint, Cint), pid, 15)
    catch
        return false
    end
    deadline = time() + timeout
    while time() < deadline
        NamedPorts.is_process_alive(pid) || return true
        sleep(0.1)
    end
    return false
end

"""
    stop_hub(; port = nothing, timeout = 10)

Stop every live FlootyHub discovered through health checks (or only `port`).
Discovery is intentionally independent of the pid/port files: those files are
written by the last server and may point at a dead or different instance.
"""
function stop_hub(; port::Union{Nothing,Integer} = nothing, timeout::Real = 10.0)
    instances = try
        if port === nothing
            hub_instances()
        else
            inst = hub_instance(Int(port))
            inst === nothing ? NamedTuple{(:port, :pid, :url),Tuple{Int,Int,String}}[] :
                               [inst]
        end
    catch
        NamedTuple{(:port, :pid, :url),Tuple{Int,Int,String}}[]
    end

    stopped = false
    for inst in instances
        _stop_hub_pid(inst.pid; timeout = timeout) || continue
        stopped = true
        route = named_port_route()
        if route !== nothing && Int(route.port) == inst.port &&
           Int(route.pid) == inst.pid
            try
                NamedPorts.remove_route!(named_port_store(), HUB_NAMED_PORT)
            catch
            end
        end
        read_hub_port() == inst.port && clear_hub_port!()
        read_hub_pid() == inst.pid && rm(hub_pid_file(); force = true)
    end
    stopped && return true

    # Fallback for a wedged server that still has a pid file but does not answer
    # /health. Preserve the old behavior rather than leaving an orphan.
    pid = read_hub_pid()
    if pid !== nothing && port === nothing
        stopped = _stop_hub_pid(pid; timeout = timeout)
        stopped && rm(hub_pid_file(); force = true)
    end
    return stopped
end
