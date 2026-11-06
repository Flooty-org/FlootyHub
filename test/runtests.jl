using FlootyHub
using HTTP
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
