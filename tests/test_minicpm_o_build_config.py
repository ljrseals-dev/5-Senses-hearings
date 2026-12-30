import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class MiniCPMOBuildConfigurationTests(unittest.TestCase):
    def test_runtime_build_pins_source_and_disables_weight_downloads(self):
        script = (ROOT / "scripts" / "build_minicpm_o_runtime.sh").read_text(encoding="utf-8")
        self.assertIn("151327f1755f0f63c5dd5e3b7ad1245d160ae09f", script)
        self.assertIn("LLAMA_BUILD_COMMON=ON", script)
        self.assertIn("LLAMA_BUILD_TOOLS=ON", script)
        self.assertIn("GGML_CUDA=OFF", script)
        self.assertIn("model_weights_downloaded", script)
        self.assertIn("CMAKE_EXPORT_COMPILE_COMMANDS=ON", script)
        self.assertIn("scoped GNU compiler workaround was not applied", script)
        self.assertIn("false", script.lower())

    def test_external_cmake_build_links_real_omni_runtime(self):
        cmake = (ROOT / "runtime" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("add_subdirectory", cmake)
        self.assertIn("LLAMA_BUILD_COMMON ON", cmake)
        self.assertIn("LLAMA_BUILD_TOOLS ON", cmake)
        self.assertIn("set_source_files_properties", cmake)
        self.assertIn("-fpermissive", cmake)
        self.assertGreater(cmake.index("set_source_files_properties"), cmake.index("\nadd_subdirectory("))
        self.assertIn('DIRECTORY "${LLAMA_OMNI_SOURCE_DIR}/src"', cmake)
        self.assertIn("target_link_libraries(senses-hearing-omni-cli PRIVATE omni llama-common", cmake)

    def test_wrapper_uses_o5_audio_api_and_actual_text_queue(self):
        source = (ROOT / "runtime" / "omni_text_cli.cpp").read_text(encoding="utf-8")
        self.assertIn("omni::OmniVersion::O5", source)
        self.assertIn("/*media_type=*/1", source)
        self.assertIn("/*use_tts=*/false", source)
        self.assertIn("stream_prefill(ctx, \"\", \"\", 0", source)
        self.assertIn("stream_prefill(ctx, args.audio, \"\", 1", source)
        self.assertIn("ctx->text_queue", source)
        self.assertIn("text.empty()", source)


if __name__ == "__main__":
    unittest.main()
