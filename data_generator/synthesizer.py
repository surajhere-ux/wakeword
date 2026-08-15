"""
Synthetic data generator using Edge TTS.
Generates positive samples (wake word in many voices) and
negative samples (random words, silence, noise).
"""

import asyncio
import io
import os
import random
import tempfile
from pathlib import Path

import edge_tts
import numpy as np
import librosa
from tqdm import tqdm

from utils.logger import get_logger
from utils.audio_utils import load_config, pad_or_trim
from data_generator.tts_adapters import FVA_TTS_Adapter

logger = get_logger("data_gen.synth")

# Common English words used as negatives — phonetically diverse, PLUS hard negatives
NEGATIVE_WORDS = [
    # Hard negatives (rhymes and phonetically similar to 'pepper')
    "paper", "proper", "supper", "stepper", "leper", "upper", 
    "heck", "pecker", "copper", "wrapper", "mapper", "dapper", 
    "flipper", "piper", "hyper", "wiper", "sniper", "zipper",
    "dipper", "nipper", "gripper", "stripper", "clipper", "shipper",
    
    # Generic background / command words
    "hello", "weather", "computer", "morning", "evening", "listen",
    "music", "volume", "setting", "kitchen", "bedroom", "living",
    "garden", "window", "curtain", "temperature", "lighter", "darker",
    "forward", "backward", "record", "cancel", "delete", "repeat",
    "letter", "better", "center", "winter", "finger", "silver",
    "number", "chapter", "master", "sister", "mister", "water",
    "power", "flower", "tower", "shower", "hammer", "manner",
    "dinner", "winner", "summer", "runner", "butter", "matter",
    "people", "purple", "apple", "couple", "little", "middle",
    "bottle", "battle", "castle", "gentle", "simple", "single",
    "trouble", "double", "handle", "candle", "bundle", "jungle",
    "open", "close", "start", "stop", "play", "pause",
    "next", "previous", "search", "find", "help", "timer",
    "alexa", "siri", "google", "jarvis", "cortana", "bixby",
]

# Variations of the wake word for positive samples
POSITIVE_PHRASES = [
    "pepper",
    "Pepper",
    "PEPPER",
    "pepper.",
    "pepper!",
    "pepper?",
    "Hey pepper",
    "Ok pepper",
]


async def _get_available_voices() -> list:
    """Fetch all available Edge TTS voices with a retry."""
    for attempt in range(3):
        try:
            voices = await edge_tts.list_voices()
            en_voices = [v for v in voices if v["Locale"].startswith("en-")]
            return en_voices
        except Exception as e:
            if attempt == 2:
                logger.error(f"Failed to get voices: {e}")
                return []
            await asyncio.sleep(2)
    return []


async def _synthesize_one(text: str, voice: str, output_path: str, rate: str = "+0%"):
    """Synthesize a single text to an audio file using Edge TTS."""
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    await communicate.save(output_path)


def _convert_to_wav_array(mp3_path: str, sr: int = 16000) -> np.ndarray:
    """Load an MP3/audio file and return float32 mono at target sr."""
    try:
        audio, _ = librosa.load(mp3_path, sr=sr, mono=True)
        return audio.astype(np.float32)
    except Exception as e:
        logger.warning(f"Failed to load {mp3_path}: {e}")
        return None


class WakeWordSynthesizer:
    """Generates synthetic wake word samples using Edge TTS."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.sr = self.config["audio"]["sample_rate"]
        self.target_duration = self.config["data_generation"]["target_duration_s"]
        self.target_samples = int(self.sr * self.target_duration)
        self.num_voices = self.config["data_generation"]["num_positive_voices"]
        
        self.data_dir = Path(self.config["paths"]["data_dir"])
        self.positive_dir = self.data_dir / "positive"
        self.negative_dir = self.data_dir / "negative"
        self.positive_dir.mkdir(parents=True, exist_ok=True)
        self.negative_dir.mkdir(parents=True, exist_ok=True)
        self._cached_voices = None

    async def get_voices(self):
        if self._cached_voices is None:
            self._cached_voices = await _get_available_voices()
        return self._cached_voices

    async def generate_positive_samples(self) -> int:
        """Generate positive (wake word) samples in multiple voices."""
        logger.info(f"Generating positive samples for '{self.config['wake_word']['phrase']}'")
        
        voices = await self.get_voices()
        if len(voices) == 0:
            logger.error("No English TTS voices found!")
            return 0
        
        # Pick diverse subset
        selected_voices = voices[:self.num_voices] if len(voices) >= self.num_voices else voices
        logger.info(f"Using {len(selected_voices)} TTS voices")
        
        count = 0
        rate_variations = ["-20%", "-10%", "+0%", "+10%", "+20%"]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            for vi, voice_info in enumerate(tqdm(selected_voices, desc="Voices")):
                voice_name = voice_info["ShortName"]
                
                for phrase in POSITIVE_PHRASES[:3]:  # Use top 3 phrase variants
                    for rate in rate_variations:
                        out_file = os.path.join(tmpdir, f"pos_{count}.mp3")
                        try:
                            await _synthesize_one(phrase, voice_name, out_file, rate=rate)
                            audio = _convert_to_wav_array(out_file, self.sr)
                            
                            if audio is not None and len(audio) > self.sr * 0.2:
                                # Trim silence from edges
                                audio_trimmed, _ = librosa.effects.trim(audio, top_db=25)
                                # Randomly place the audio in the target window to prevent position bias
                                if len(audio_trimmed) < self.target_samples:
                                    pad_total = self.target_samples - len(audio_trimmed)
                                    pad_left = random.randint(0, pad_total)
                                    pad_right = pad_total - pad_left
                                    audio_final = np.pad(audio_trimmed, (pad_left, pad_right))
                                else:
                                    # Random crop if too long
                                    excess = len(audio_trimmed) - self.target_samples
                                    start = random.randint(0, excess)
                                    audio_final = audio_trimmed[start:start+self.target_samples]
                                
                                save_path = self.positive_dir / f"positive_{voice_name}_{count:05d}.npy"
                                np.save(save_path, audio_final.astype(np.float32))
                                count += 1
                        except Exception as e:
                            logger.debug(f"Skipping {voice_name} rate={rate}: {e}")
                            continue
        
        logger.info(f"Generated {count} positive samples")
        return count

    async def generate_negative_samples(self, target_count: int) -> int:
        """Generate negative samples: other words, silence, noise."""
        logger.info(f"Generating {target_count} negative samples")
        
        voices = await self.get_voices()
        if not voices:
            return 0
            
        selected_voices = random.sample(voices, min(30, len(voices)))
        
        count = 0
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Speech negatives (other words)
            speech_target = int(target_count * 0.7)
            words_per_voice = max(1, speech_target // len(selected_voices))
            
            for voice_info in tqdm(selected_voices, desc="Negative voices"):
                voice_name = voice_info["ShortName"]
                chosen_words = random.sample(NEGATIVE_WORDS, min(words_per_voice, len(NEGATIVE_WORDS)))
                
                for word in chosen_words:
                    out_file = os.path.join(tmpdir, f"neg_{count}.mp3")
                    try:
                        rate = random.choice(["-10%", "+0%", "+10%"])
                        await _synthesize_one(word, voice_name, out_file, rate=rate)
                        audio = _convert_to_wav_array(out_file, self.sr)
                        
                        if audio is not None and len(audio) > self.sr * 0.1:
                            audio_trimmed, _ = librosa.effects.trim(audio, top_db=25)
                            
                            # Randomly place in window just like positive samples
                            if len(audio_trimmed) < self.target_samples:
                                pad_total = self.target_samples - len(audio_trimmed)
                                pad_left = random.randint(0, pad_total)
                                pad_right = pad_total - pad_left
                                audio_final = np.pad(audio_trimmed, (pad_left, pad_right))
                            else:
                                excess = len(audio_trimmed) - self.target_samples
                                start = random.randint(0, excess)
                                audio_final = audio_trimmed[start:start+self.target_samples]
                            
                            save_path = self.negative_dir / f"negative_{voice_name}_{count:05d}.npy"
                            np.save(save_path, audio_final.astype(np.float32))
                            count += 1
                            
                            if count >= speech_target:
                                break
                    except Exception:
                        continue
                
                if count >= speech_target:
                    break
            
            # Silence / noise negatives
            noise_target = target_count - count
            logger.info(f"Generating {noise_target} noise/silence negatives")
            
            for i in range(noise_target):
                noise_type = random.choice(["silence", "white", "pink", "brownian"])
                
                if noise_type == "silence":
                    audio = np.zeros(self.target_samples, dtype=np.float32)
                    # Add tiny ambient noise
                    audio += np.random.randn(self.target_samples).astype(np.float32) * 0.001
                elif noise_type == "white":
                    amplitude = random.uniform(0.01, 0.1)
                    audio = np.random.randn(self.target_samples).astype(np.float32) * amplitude
                elif noise_type == "pink":
                    # Approximate pink noise via filtering
                    white = np.random.randn(self.target_samples).astype(np.float32)
                    # Simple rolling average for pink-ish noise
                    kernel_size = 64
                    kernel = np.ones(kernel_size) / kernel_size
                    audio = np.convolve(white, kernel, mode="same").astype(np.float32)
                    audio *= random.uniform(0.01, 0.1) / (np.abs(audio).max() + 1e-8)
                else:  # brownian
                    audio = np.cumsum(np.random.randn(self.target_samples)).astype(np.float32)
                    audio *= random.uniform(0.01, 0.05) / (np.abs(audio).max() + 1e-8)
                
                save_path = self.negative_dir / f"negative_noise_{count:05d}.npy"
                np.save(save_path, audio)
                count += 1
        
        
        logger.info(f"Generated {count} negative samples")
        return count

    async def generate_advanced_negatives(self, target_count: int) -> int:
        """Generate hard negative samples using advanced TTS engines (Piper, etc)."""
        logger.info(f"Generating {target_count} advanced hard negative samples")
        count = 0
        engines = ["piper", "indic_parler"]
        phrases = ["paper", "super", "what the", "heck", "rat", "let", "shut up", "proper", "supper", "hello"]
        
        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(target_count):
                engine = random.choice(engines)
                phrase = random.choice(phrases)
                
                adapter = FVA_TTS_Adapter(engine)
                if not adapter.provider:
                    continue
                    
                out_file = os.path.join(tmpdir, f"adv_neg_{count}.wav")
                try:
                    await adapter.synthesize_to_file(phrase, out_file)
                    audio = _convert_to_wav_array(out_file, self.sr)
                    
                    if audio is not None and len(audio) > self.sr * 0.1:
                        audio_trimmed, _ = librosa.effects.trim(audio, top_db=25)
                        
                        if len(audio_trimmed) < self.target_samples:
                            pad_total = self.target_samples - len(audio_trimmed)
                            pad_left = random.randint(0, pad_total)
                            pad_right = pad_total - pad_left
                            audio_final = np.pad(audio_trimmed, (pad_left, pad_right))
                        else:
                            excess = len(audio_trimmed) - self.target_samples
                            start = random.randint(0, excess)
                            audio_final = audio_trimmed[start:start+self.target_samples]
                        
                        save_path = self.negative_dir / f"adv_negative_{engine}_{count:05d}.npy"
                        np.save(save_path, audio_final.astype(np.float32))
                        count += 1
                except Exception as e:
                    logger.debug(f"Failed advanced negative generation with {engine}: {e}")
                    
        return count

    async def generate_all(self) -> dict:
        """Run the full synthesis pipeline."""
        pos_count = await self.generate_positive_samples()
        
        neg_target = int(pos_count * self.config["data_generation"]["negative_ratio"])
        neg_count = await self.generate_negative_samples(max(neg_target, 200))
        adv_neg_count = await self.generate_advanced_negatives(max(int(neg_target * 0.2), 50))
        
        return {"positive": pos_count, "negative": neg_count + adv_neg_count}
