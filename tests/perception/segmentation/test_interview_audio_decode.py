"""Verify local audio decoding and the operator-facing transcription error."""

from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import offline_sop_pipeline as pipeline
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class FakeSoundFileError(Exception):
    pass


class InterviewAudioDecodeTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name).resolve()
        self.source = self.project / "demo_001.m4a"
        self.source.write_bytes(b"synthetic audio")
        self.root = pipeline.batch_root("test_batch", self.project)
        self.soundfile = SimpleNamespace(LibsndfileError=FakeSoundFileError, info=lambda _: SimpleNamespace(frames=10))
        modules = patch.dict("sys.modules", {"soundfile": self.soundfile, "audioread": None})
        modules.start()
        self.addCleanup(modules.stop)

    def test_recognized_audio_uses_original_without_ffmpeg(self):
        model = Mock()
        with patch.object(pipeline.shutil, "which") as which:
            result = pipeline.transcribe_qwen_audio(model, self.source, self.root / "asr", "demo_001", "Chinese")
        self.assertIs(result, model.transcribe.return_value)
        model.transcribe.assert_called_once_with(audio=str(self.source), language="Chinese", return_time_stamps=True)
        which.assert_not_called()

    def test_transcribe_retries_decoding_and_keeps_original_checksum(self):
        checksum = pipeline.digest_file(self.source)
        manifest = self.root / "corpus_manifest.csv"
        pipeline.save_manifest(manifest, [{
            "demo_id": "demo_001", "audio_path": self.source.name, "sha256": checksum,
            "authorization_status": "approved", "asr_status": "pending",
        }])
        model = Mock()
        result = SimpleNamespace(language="Chinese")
        model.transcribe.side_effect = [FakeSoundFileError("unrecognized input"), [result]]
        args = Namespace(project_root=self.project, batch_id="test_batch", demo_id="demo_001",
                         asr_backend="qwen3-asr", language="zh")

        def convert(command, **kwargs):
            self.assertEqual(command[command.index("-i") + 1], str(self.source))
            self.assertEqual(command[command.index("-protocol_whitelist") + 1], "file")
            self.assertEqual(command[command.index("-ar") + 1], "16000")
            self.assertEqual(command[command.index("-ac") + 1], "1")
            self.assertEqual(command[command.index("-c:a") + 1], "pcm_s16le")
            Path(command[-1]).write_bytes(b"decoded fixture")
            return SimpleNamespace(returncode=0, stderr="")

        with (
            patch.object(pipeline, "load_asr_backend", return_value=(model, "asr", "aligner")),
            patch.object(pipeline, "qwen_segments", return_value=[{"demo_id": "demo_001"}]),
            patch.object(pipeline.shutil, "which", return_value="/test/ffmpeg"),
            patch.object(pipeline.subprocess, "run", side_effect=convert),
        ):
            pipeline.cmd_transcribe(args)
        wav_path = Path(model.transcribe.call_args.kwargs["audio"])
        self.assertEqual(wav_path.suffix, ".wav")
        self.assertFalse(wav_path.exists())
        self.assertEqual(pipeline.digest_file(self.source), checksum)
        row = pipeline.read_manifest(manifest)[0]
        self.assertEqual(row["sha256"], checksum)
        self.assertEqual(row["audio_path"], self.source.name)
        self.assertEqual(row["asr_status"], "complete")

    def test_decoder_failure_names_sample_and_cleans_up(self):
        model = Mock()
        model.transcribe.side_effect = FakeSoundFileError("unrecognized input")
        work_dir = self.root / "asr"
        with (
            patch.object(pipeline.shutil, "which", return_value="/test/ffmpeg"),
            patch.object(pipeline.subprocess, "run", return_value=SimpleNamespace(
                returncode=1, stderr="moov atom not found",
            )),
        ):
            with self.assertRaisesRegex(pipeline.PipelineError, "demo_001 FFmpeg 解码失败.*moov atom not found"):
                pipeline.transcribe_qwen_audio(model, self.source, work_dir, "demo_001", "Chinese")
        self.assertEqual(list(work_dir.iterdir()), [])
        model.transcribe.assert_called_once()

    def test_job_keeps_pipeline_error_before_cleanup_warning(self):
        service = InterviewWorkflowService(self.project)
        program = self.project / "failing_job.py"
        program.write_text("print('错误：demo_001 FFmpeg 解码失败')\nprint('NCCL cleanup warning')\nraise SystemExit(2)\n",
                           encoding="utf-8")
        service.pipeline = program
        service._run_job("test_batch", {"job_id": "test-job"}, [("音频转写", [], None)])
        state = service._load_job("test_batch")
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["message"], "错误：demo_001 FFmpeg 解码失败")
        log = self.root / "review" / "web_jobs" / "test-job.log"
        self.assertIn("NCCL cleanup warning", log.read_text(encoding="utf-8"))
