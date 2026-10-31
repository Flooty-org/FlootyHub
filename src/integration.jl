function hub_base_url()
    url = strip(get(ENV, "FLOOTYHUB_URL", ""))
    if !isempty(url)
        return resolve_named_port_url(url)
    end
    route = named_port_route()
    if route !== nothing
        return openai_base_url("127.0.0.1", route.port)
    end
    # No named-port route: prefer a persisted serve port, then check the
    # default port only if it is actually FlootyHub (not e.g. Ollama).
    ports = Int[]
    hp = read_hub_port()
    hp !== nothing && push!(ports, hp)
    push!(ports, default_port())
    unique!(ports)
    for port in ports
        base = openai_base_url("127.0.0.1", port)
        root = replace(base, r"/v1/?$" => "")
        try
            resp = HTTP.get(root * "/health"; readtimeout = 2)
            occursin("\"status\"", String(resp.body)) || continue
            return base
        catch
            continue
        end
    end
    return ""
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
        obj = JSON3.read(String(resp.body))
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
        obj = JSON3.read(String(resp.body))
        return (loading = as_bool(json_get(obj, :loading, false)),
                model = String(as_string(json_get(obj, :loading_model, ""))))
    catch
        return (loading = false, model = "")
    end
end
