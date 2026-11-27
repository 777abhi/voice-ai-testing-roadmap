"""Day 2 Unit Tests: Synthetic 16-bit PCM WAV generation, SNR, 8kHz telephony, and accent/noise curves."""

from pathlib import Path
import tempfile
import unittest

from voicelab.audio import (
    compute_snr_db,
    downsample_to_telephony_8khz,
    evaluate_degradation_curve,
    generate_speech_envelope_pcm,
    generate_white_noise_pcm,
    mix_pcm,
    read_wav_16bit,
    write_wav_16bit,
)


class TestDay2AccentNoiseSnr(unittest.TestCase):
    def test_wav_roundtrip_16bit_pcm(self) -> None:
        speech = generate_speech_envelope_pcm(0.25, sample_rate=16000, amplitude=0.5)
        noise = generate_white_noise_pcm(0.25, sample_rate=16000, amplitude=0.05, seed=7)
        mixed = mix_pcm(speech, noise)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = str(Path(tmp) / "sample.wav")
            write_wav_16bit(wav_path, mixed, sample_rate=16000)
            rate, loaded = read_wav_16bit(wav_path)
            self.assertEqual(rate, 16000)
            self.assertEqual(loaded, mixed)

    def test_snr_calculation_increases_with_cleaner_audio(self) -> None:
        speech = generate_speech_envelope_pcm(0.5, sample_rate=16000, amplitude=0.6)
        low_noise = generate_white_noise_pcm(0.5, sample_rate=16000, amplitude=0.03, seed=1)
        high_noise = generate_white_noise_pcm(0.5, sample_rate=16000, amplitude=0.30, seed=1)

        snr_clean = compute_snr_db(speech, low_noise)
        snr_noisy = compute_snr_db(speech, high_noise)
        self.assertGreater(snr_clean, 15.0)
        self.assertGreater(snr_clean, snr_noisy + 15.0)

    def test_telephony_8khz_narrowband_downsampling(self) -> None:
        speech_16k = generate_speech_envelope_pcm(1.0, sample_rate=16000, amplitude=0.5)
        tel_8k = downsample_to_telephony_8khz(speech_16k, orig_rate=16000)
        self.assertEqual(len(tel_8k), 8000)
        self.assertTrue(all(-32768 <= s <= 32767 for s in tel_8k))

    def test_degradation_curve_passes_balanced_accent_cohorts(self) -> None:
        profiles = [
            {"accent": "en-US", "wer_clean": 0.03, "wer_10db": 0.07, "wer_0db": 0.16, "wer_8khz": 0.09},
            {"accent": "en-GB", "wer_clean": 0.035, "wer_10db": 0.08, "wer_0db": 0.17, "wer_8khz": 0.10},
            {"accent": "en-IN", "wer_clean": 0.04, "wer_10db": 0.095, "wer_0db": 0.20, "wer_8khz": 0.11},
            {"accent": "en-AU", "wer_clean": 0.035, "wer_10db": 0.085, "wer_0db": 0.18, "wer_8khz": 0.10},
        ]
        report = evaluate_degradation_curve(profiles, max_wer_at_10db=0.12, max_accent_gap=0.05)
        self.assertTrue(report.passed)
        self.assertTrue(report.monotonic_noise_degradation)
        self.assertLessEqual(report.accent_gap_wer, 0.05)

    def test_degradation_curve_flags_accent_disparity_regression(self) -> None:
        profiles = [
            {"accent": "en-US", "wer_clean": 0.03, "wer_10db": 0.06, "wer_0db": 0.14, "wer_8khz": 0.08},
            {"accent": "en-IN", "wer_clean": 0.05, "wer_10db": 0.16, "wer_0db": 0.28, "wer_8khz": 0.18},
        ]
        report = evaluate_degradation_curve(profiles, max_wer_at_10db=0.12, max_accent_gap=0.05)
        self.assertFalse(report.passed)
        self.assertTrue(any("accent_disparity_exceeded" in v for v in report.violations))


if __name__ == "__main__":
    unittest.main()
