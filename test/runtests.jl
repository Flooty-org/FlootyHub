using FlootyHub
using HTTP
using Pkg
using Test

@testset "FlootyHub" begin
    @testset "Model spec parsing" begin
        @test FlootyHub.split_model_spec("qwen3:0.6b") ==
              ("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M")
        @test FlootyHub.split_model_spec("org/repo:Q5_K_M") ==
              ("org/repo", "Q5_K_M")
        @test FlootyHub.split_model_spec("org/repo") == ("org/repo", "")
    end

    @testset "GGUF metadata parsing" begin
        @test FlootyHub.quant_from_filename("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") ==
              "Q4_K_M"
        @test FlootyHub.params_from_filename("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") ==
              "0.5B"
        @test FlootyHub.family_from_filename("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf") ==
              "qwen"
        @test FlootyHub.family_from_filename("SmolLM2-135M-Instruct-Q8_0.gguf") ==
              "smollm"
    end

    @testset "Quant selection" begin
        files = [
            FlootyHub.HFFile("model-Q4_K_M.gguf", 2, ""),
            FlootyHub.HFFile("model-Q8_0.gguf", 3, ""),
            FlootyHub.HFFile("mmproj-model.gguf", 1, ""),
        ]
        @test FlootyHub.select_hf_file(files, "").filename == "model-Q4_K_M.gguf"
        @test FlootyHub.select_hf_file(files, "q8_0").filename == "model-Q8_0.gguf"
        @test FlootyHub.available_quants(files) == ["Q4_K_M", "Q8_0"]
    end

    @testset "Registry round trip" begin
        mktempdir() do home
            withenv("FLOOTYHUB_HOME" => home) do
                entry = ModelEntry(;
                    name = "qwen-test:q4",
                    repo = "org/repo",
                    file = "model.gguf",
                    quant = "Q4_K_M",
                    size = 1024,
                    sha256 = "abc",
                    tree = "def",
                    family = "qwen",
                    parameters = "0.5B",
                    created_at = "now",
                    source = "test",
                    roles = ["decision", "speech"],
                )
                register_model!(entry)
                loaded = model_entry("qwen-test:q4")
                @test loaded !== nothing
                @test loaded.name == entry.name
                @test loaded.repo == entry.repo
                @test loaded.quant == entry.quant
                @test loaded.size == entry.size
                @test loaded.roles == ["decision", "speech"]
                @test FlootyHub.model_roles(loaded) == ["decision", "speech"]
                @test length(installed_models()) == 1
                @test isempty(FlootyHub.available_models())
                @test FlootyHub.downloadedModels() == Dict{String,String}()
                record = model_record(loaded; installed = false)
                @test record.name == "qwen-test:q4"
                @test record.installed == false
                @test unregister_model!("qwen-test:q4")
                @test model_entry("qwen-test:q4") === nothing
            end
        end
    end

    @testset "Legacy registry entry" begin
        mktempdir() do home
            withenv("FLOOTYHUB_HOME" => home) do
                registry_dir = FlootyHub.hub_paths().registry
                mkpath(registry_dir)
                write(joinpath(registry_dir, "models.json"), """
                {"id":"models","models":[{"name":"old:test","repo":"","file":"model.gguf","quant":"Q4_K_M","size":1,"sha256":"","tree":"","family":"qwen","parameters":"","created_at":"now","source":"test"}]}
                """)
                entry = model_entry("old:test")
                @test entry !== nothing
                @test entry.name == "old:test"
                @test entry.metadata_file == ""
                @test entry.roles == String[]
                @test entry.model_defaults == Dict{String,String}()
            end
        end
    end

    @testset "Artifact metadata" begin
        dir = mktempdir()
        write(joinpath(dir, "model.toml"), """
        name = "meta-test"
        repo = "org/repo"
        revision = "abc123"
        quant = "Q4_K_M"
        main = "model.gguf"
        capabilities = ["vision"]

        [defaults]
        temperature = "0.7"

        [[files]]
        role = "main"
        name = "model.gguf"
        repo = "org/repo"
        repo_file = "model-Q4_K_M.gguf"
        url = "https://huggingface.co/org/repo/resolve/abc123/model-Q4_K_M.gguf"
        size = 1024
        sha256 = "deadbeef"
        """)
        meta = FlootyHub.read_model_metadata(joinpath(dir, "model.toml"))
        @test meta.name == "meta-test"
        @test meta.repo == "org/repo"
        @test meta.revision == "abc123"
        @test meta.quant == "Q4_K_M"
        @test meta.defaults["temperature"] == "0.7"
        @test meta.capabilities == ["vision"]
        @test length(meta.files) == 1
        @test meta.files[1].repo_file == "model-Q4_K_M.gguf"
    end

    @testset "Artifact model bundle" begin
        mktempdir() do home
            withenv("FLOOTYHUB_HOME" => home) do
                bundle = mktempdir()
                write(joinpath(bundle, "model.gguf"), "GGUF")
                write(joinpath(bundle, "mmproj.gguf"), "MMPROJ")
                write(joinpath(bundle, "draft.gguf"), "DRAFT")
                write(joinpath(bundle, "template.txt"), "TEMPLATE")

                entry = FlootyHub.import_model!(bundle; name = "bundle:test",
                                                repo = "org/repo", revision = "abc123",
                                                progress = nothing)
                artdir = FlootyHub.model_bundle_dir(entry)
                metadata = FlootyHub.model_metadata(entry)
                @test entry.tree != ""
                @test artdir !== nothing
                @test FlootyHub.model_path(entry) == joinpath(artdir, "model.gguf")
                @test FlootyHub.model_available(entry)
                @test FlootyHub.model_bundle_file(entry, "mmproj.gguf") ==
                      joinpath(artdir, "mmproj.gguf")
                @test FlootyHub.model_bundle_file(entry, "draft.gguf") ==
                      joinpath(artdir, "draft.gguf")
                @test metadata.repo == "org/repo"
                @test metadata.revision == "abc123"
                @test metadata.quant == "GGUF"
                @test metadata.main == "model.gguf"
                @test metadata.files[1].repo_file == "model.gguf"
                @test !isempty(metadata.files[1].url)
                artifact_meta = Pkg.Artifacts.artifact_meta(
                    FlootyHub.artifact_binding_name(entry.name),
                    FlootyHub.hub_paths().artifacts)
                @test artifact_meta !== nothing
                @test artifact_meta["repo"] == "org/repo"
                @test artifact_meta["revision"] == "abc123"
                @test artifact_meta["quant"] == "GGUF"
                @test artifact_meta["files"][1]["repo_file"] == "model.gguf"
                @test !any(endswith(".tar.gz"), readdir(FlootyHub.hub_paths().tmp))

                @test FlootyHub.remove_model!("bundle:test")
                @test !FlootyHub.model_available(entry)
            end
        end
    end

    @testset "Legacy model migration" begin
        mktempdir() do home
            withenv("FLOOTYHUB_HOME" => home) do
                legacy_dir = FlootyHub.model_storage_dir("legacy:test")
                mkpath(legacy_dir)
                write(joinpath(legacy_dir, "model.gguf"), "GGUF")
                entry = ModelEntry(;
                    name = "legacy:test",
                    file = "model.gguf",
                    quant = "GGUF",
                    size = 4,
                    tree = "",
                    artifact_file = "model.gguf",
                    created_at = "now",
                    source = "test",
                )
                register_model!(entry)
                result = FlootyHub.migrate_model_storage!()
                @test result.migrated == 1
                loaded = model_entry("legacy:test")
                @test loaded !== nothing
                @test loaded.tree != ""
                @test FlootyHub.model_available(loaded)
                @test FlootyHub.remove_model!("legacy:test")
            end
        end
    end

    @testset "OpenAI argument coercion" begin
        @test FlootyHub.as_stops([["a", "b"], "c"]) == ["a", "b", "c"]
        @test FlootyHub.as_stops("stop") == ["stop"]
        @test FlootyHub.as_string([1, 2]) == "[1, 2]"
    end

    @testset "KV cache" begin
        mktempdir() do home
            withenv("FLOOTYHUB_HOME" => home) do
                entry = ModelEntry(;
                    name = "cache:test",
                    repo = "",
                    file = "model.gguf",
                    quant = "Q4_K_M",
                    tree = "artifact-tree",
                    artifact_file = "model.gguf",
                )
                key = FlootyHub.kv_cache_key(entry, 4096)
                @test key == FlootyHub.kv_cache_key(entry, 4096)
                @test key != FlootyHub.kv_cache_key(entry, 8192)
                data = UInt8['s', 't', 'a', 't', 'e']
                FlootyHub.write_kv_cache_bytes!(key, data)
                @test FlootyHub.read_kv_cache_bytes(key) == data
                @test FlootyHub.remove_kv_cache!("cache:test") == 1
                @test FlootyHub.read_kv_cache_bytes(key) === nothing
            end
        end
    end

    @testset "Bearer authorization" begin
        request = HTTP.Messages.Request("GET", "/api/tags",
                                        ["Authorization" => "Bearer secret"])
        @test FlootyHub.request_authorized(request, "")
        @test FlootyHub.request_authorized(request, "secret")
        @test !FlootyHub.request_authorized(request, "wrong")
        @test !FlootyHub.request_authorized(
            HTTP.Messages.Request("GET", "/api/tags"), "secret")
    end

    @testset "Idle unload" begin
        host = ModelHost()
        @test host.last_used[] == 0.0
        FlootyHub.touch!(host)
        @test host.last_used[] > 0.0
        @test !FlootyHub.unload_idle!(host, 0)
        @test !FlootyHub.unload_idle!(host, 60)
    end

    @testset "Flooty URL override" begin
        withenv("FLOOTYHUB_URL" => "http://127.0.0.1:1234") do
            @test FlootyHub.hub_openai_url() == "http://127.0.0.1:1234/v1"
        end
    end

    @testset "NamedPort remap" begin
        mktempdir() do dir
            old = get(ENV, "NAMEDPORTS_STATE_DIR", "")
            ENV["NAMEDPORTS_STATE_DIR"] = dir
            try
                withenv("FLOOTYHUB_URL" => "") do
                    @test FlootyHub.remap_named_port!(4567; name = "flootyhub",
                                                      pid = getpid()) ==
                          "http://flootyhub.localhost:1355"
                    @test FlootyHub.resolve_named_port_url(
                        "http://flootyhub.localhost:1355/v1") == "http://127.0.0.1:4567/v1"
                    @test FlootyHub.remap_named_port!(4568; name = "flootyhub",
                                                      pid = getpid()) ==
                          "http://flootyhub.localhost:1355"
                    @test FlootyHub.resolve_named_port_url(
                        "http://flootyhub.localhost:1355/v1") == "http://127.0.0.1:4568/v1"
                end
            finally
                isempty(old) ? delete!(ENV, "NAMEDPORTS_STATE_DIR") :
                               (ENV["NAMEDPORTS_STATE_DIR"] = old)
            end
        end
    end
end
