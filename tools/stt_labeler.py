import os
import sys
import time
import asyncio
import sqlite3
import re
import soundfile as sf
import numpy as np
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("tools.stt_labeler")

# Add flash_voice_assistant to path
FVA_PATH = Path(r"Z:\AI\flash_voice_assistant\flash_voice_assistant")
if not FVA_PATH.exists():
    logger.error(f"Flash Voice Assistant not found at {FVA_PATH}")
    sys.exit(1)
    
sys.path.append(str(FVA_PATH.parent)) # parent so 'flash_voice_assistant' is a module, wait, actually let's just use sys.path.append(str(FVA_PATH))

# Let's adjust path carefully
sys.path.insert(0, str(FVA_PATH))

# We need to set environment variables or mock the config if needed
try:
    from app.realtime.stt import SherpaOnnxNemotronStreamingSTTProvider
    from app.realtime.interfaces import AudioFrame
except ImportError as e:
    logger.error(f"Failed to import from flash_voice_assistant: {e}")
    sys.exit(1)

class STTLabeler:
    def __init__(self, db_path="data/live/metadata.db"):
        self.db_path = Path(db_path)
        self.provider = SherpaOnnxNemotronStreamingSTTProvider()
        
    async def initialize(self):
        # 16kHz is expected by STT
        await self.provider.start(language="en-IN", sample_rate=16000)
        
    async def transcribe_file(self, audio_path: str) -> tuple[str, float]:
        """Transcribe a single audio file and return (text, confidence)."""
        audio, sr = sf.read(audio_path, dtype='int16')
        
        # Ensure mono
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1).astype(np.int16)
            
        # We need to provide the PCM bytes
        pcm_bytes = audio.tobytes()
        
        # Build audio frame
        frame = AudioFrame(
            pcm=pcm_bytes,
            sample_rate=sr,
            channels=1,
            sequence=0,
            client_capture_ms=0,
            received_at_ms=time.time() * 1000
        )
        
        await self.provider.reset()
        
        # Process audio
        final_text = ""
        final_confidence = 0.0
        
        async for event in self.provider.accept_audio(frame):
            if event.text:
                final_text = event.text
                if event.confidence is not None:
                    final_confidence = event.confidence
                    
        async for event in self.provider.finalize_turn():
            if event.text:
                final_text = event.text
                if event.confidence is not None:
                    final_confidence = event.confidence
                    
        return final_text, final_confidence

    async def label_untranscribed(self):
        """Find all clips without STT transcripts and label them."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("SELECT clip_id, audio_path FROM clips WHERE stt_primary IS NULL OR stt_primary = ''")
        rows = c.fetchall()
        
        if not rows:
            logger.info("No un-transcribed clips found.")
            conn.close()
            return
            
        logger.info(f"Found {len(rows)} clips to transcribe...")
        
        for clip_id, audio_path in rows:
            if not os.path.exists(audio_path):
                logger.warning(f"Audio file missing: {audio_path}")
                continue
                
            try:
                text, conf = await self.transcribe_file(audio_path)
                logger.info(f"[{clip_id}] Transcription: '{text}' (conf: {conf:.2f})")
                
                # Auto-label based on transcript
                text_lower = text.lower()
                auto_label = "unreviewed"
                if re.search(r'\b(pepper|peper|peppar)\b', text_lower):
                    auto_label = "correct"
                elif re.search(r'\b(paper|super|proper|mapper|dapper)\b', text_lower):
                    auto_label = "hard_negative"
                elif text.strip() != "":
                    auto_label = "false_positive"
                
                c.execute("""
                    UPDATE clips 
                    SET stt_primary = ?, label = ?, label_source = 'auto_stt'
                    WHERE clip_id = ?
                """, (text, auto_label, clip_id))
                conn.commit()
            except Exception as e:
                logger.error(f"Failed to transcribe {clip_id}: {e}")
                
        conn.close()
        logger.info("STT Labeling complete.")

async def main():
    labeler = STTLabeler()
    await labeler.initialize()
    await labeler.label_untranscribed()

if __name__ == "__main__":
    asyncio.run(main())
