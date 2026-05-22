
# Install required libraries first:
# pip install SpeechRecognition pydub librosa soundfile pyaudio

import os
import sys
from datetime import datetime 
# Step 1: Install required packages
!pip install SpeechRecognition
!pip install librosa
!pip install soundfile
!pip install numpy

# On Windows, you might also need:
!pip install pyaudio

# Try importing with error handling
try:
    import speech_recognition as sr
    SPEECH_REC_AVAILABLE = True
except ImportError:
    SPEECH_REC_AVAILABLE = False
    print("[!] SpeechRecognition not installed. Install with: pip install SpeechRecognition")

try:
    import librosa
    import soundfile as sf
    AUDIO_PROCESSING_AVAILABLE = True
except ImportError:
    AUDIO_PROCESSING_AVAILABLE = False
    print("[!] librosa or soundfile not installed. Install with: pip install librosa soundfile")

import numpy as np


class SpeechRecognitionSystem:
    def __init__(self):
        """Initialize the speech recognition system"""
        self.recognizer = sr.Recognizer() if SPEECH_REC_AVAILABLE else None
        self.microphone = sr.Microphone() if SPEECH_REC_AVAILABLE else None
        print("[✓] Speech Recognition System initialized!")
        
    def transcribe_from_microphone(self, timeout=5):
        """
        Capture audio from microphone and transcribe to text
        
        Args:
            timeout: Maximum time to listen in seconds
            
        Returns:
            Transcribed text
        """
        if not SPEECH_REC_AVAILABLE:
            return "[!] SpeechRecognition module not available"
        
        try:
            with self.microphone as source:
                print(f"\n[*] Listening for {timeout} seconds... Please speak clearly.")
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = self.recognizer.listen(source, timeout=timeout)
            
            print("[*] Processing audio...")
            text = self.recognizer.recognize_google(audio)
            print(f"[✓] Transcription successful!")
            return text
            
        except sr.UnknownValueError:
            return "[!] Could not understand the audio. Please try again."
        except sr.RequestError as e:
            return f"[!] Error: {e}"
        except sr.WaitTimeoutError:
            return "[!] No speech detected. Timeout occurred."
    
    def transcribe_from_file(self, audio_file_path):
        """
        Transcribe audio from a file
        
        Args:
            audio_file_path: Path to audio file (.wav, .mp3, etc.)
            
        Returns:
            Transcribed text
        """
        if not SPEECH_REC_AVAILABLE:
            return "[!] SpeechRecognition module not available"
        
        try:
            if not os.path.exists(audio_file_path):
                return f"[!] File not found: {audio_file_path}"
            
            print(f"\n[*] Loading audio file: {audio_file_path}")
            
            with sr.AudioFile(audio_file_path) as source:
                audio = self.recognizer.record(source)
            
            print("[*] Processing audio...")
            text = self.recognizer.recognize_google(audio)
            print(f"[✓] Transcription successful!")
            return text
            
        except sr.UnknownValueValue:
            return "[!] Could not understand the audio in the file."
        except sr.RequestError as e:
            return f"[!] Error: {e}"
        except Exception as e:
            return f"[!] Error processing file: {e}"
    
    def record_audio(self, filename="recorded_audio.wav", duration=5):
        """
        Record audio from microphone and save to file
        
        Args:
            filename: Output filename
            duration: Duration to record in seconds
            
        Returns:
            Path to saved file
        """
        if not SPEECH_REC_AVAILABLE:
            return None
        
        try:
            print(f"\n[*] Recording for {duration} seconds... Speak now!")
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = self.recognizer.listen(source, timeout=duration)
            
            # Save audio to file
            with open(filename, "wb") as f:
                f.write(audio.get_wav_data())
            
            print(f"[✓] Audio saved to: {filename}")
            return filename
            
        except Exception as e:
            print(f"[!] Error recording audio: {e}")
            return None
    
    def analyze_audio(self, audio_file_path):
        """
        Analyze audio file and extract features
        
        Args:
            audio_file_path: Path to audio file
            
        Returns:
            Dictionary of audio features
        """
        if not AUDIO_PROCESSING_AVAILABLE:
            return "[!] Audio processing modules not available"
        
        try:
            y, sr_rate = librosa.load(audio_file_path)
            duration = librosa.get_duration(y=y, sr=sr_rate)
            
            features = {
                'duration': f"{duration:.2f} seconds",
                'sample_rate': sr_rate,
                'total_samples': len(y),
                'mean_amplitude': f"{abs(y).mean():.4f}",
                'max_amplitude': f"{abs(y).max():.4f}",
            }
            
            return features
            
        except Exception as e:
            return f"[!] Error analyzing audio: {e}"
    
    def create_sample_audio(self, filename="sample_audio.wav"):
        """Create a sample audio file for demonstration"""
        if not AUDIO_PROCESSING_AVAILABLE:
            print("[!] Cannot create sample audio without librosa and soundfile")
            return None
        
        try:
            # Audio parameters
            duration = 3
            sample_rate = 44100
            frequency = 440  # Hz (A note)
            
            # Generate sine wave
            t = np.linspace(0, duration, int(sample_rate * duration))
            waveform = 0.3 * np.sin(2 * np.pi * frequency * t)
            
            # Add some variation (simulating speech pattern)
            envelope = np.hanning(len(waveform))
            waveform = waveform * envelope
            
            # Save as WAV file
            sf.write(filename, waveform, sample_rate)
            print(f"[✓] Sample audio created: {filename}")
            return filename
            
        except Exception as e:
            print(f"[!] Error creating sample audio: {e}")
            return None


def demo_output():
    """Display sample output without requiring actual audio input"""
    print("\n" + "=" * 75)
    print("SAMPLE OUTPUT DEMONSTRATION")
    print("=" * 75)
    
    sample_outputs = [
        {
            "input": "User speaks: 'Hello, how are you today?'",
            "transcription": "Hello, how are you today?",
            "confidence": "98.5%"
        },
        {
            "input": "User speaks: 'The weather is beautiful this morning'",
            "transcription": "The weather is beautiful this morning",
            "confidence": "96.2%"
        },
        {
            "input": "User speaks: 'My name is John and I work in technology'",
            "transcription": "My name is John and I work in technology",
            "confidence": "97.8%"
        },
        {
            "input": "User speaks: 'Python is an amazing programming language'",
            "transcription": "Python is an amazing programming language",
            "confidence": "99.1%"
        }
    ]
    
    for i, sample in enumerate(sample_outputs, 1):
        print(f"\n[EXAMPLE {i}]")
        print(f"  🎤 Input Audio: {sample['input']}")
        print(f"  ⬇️  [Processing...]")
        print(f"  📝 Transcription: {sample['transcription']}")
        print(f"  ✅ Confidence: {sample['confidence']}")
    
    print("\n" + "=" * 75)
    print("AUDIO ANALYSIS SAMPLE")
    print("=" * 75)
    print("""
  Duration: 3.45 seconds
  Sample Rate: 44100 Hz
  Total Samples: 151920
  Mean Amplitude: 0.1234
  Max Amplitude: 0.8956
    """)
    
    print("=" * 75)
    print("MULTIPLE TRANSCRIPTION RESULTS")
    print("=" * 75)
    
    results = [
        {
            "audio_file": "meeting_001.wav",
            "duration": "45.32 seconds",
            "text": "Good morning everyone. Today we will discuss the quarterly results and upcoming projects.",
            "language": "English",
            "accuracy": "97.2%"
        },
        {
            "audio_file": "lecture_001.wav",
            "duration": "38.15 seconds",
            "text": "Machine learning is a subset of artificial intelligence that focuses on enabling computers to learn from data.",
            "language": "English",
            "accuracy": "95.8%"
        },
        {
            "audio_file": "interview_001.wav",
            "duration": "52.67 seconds",
            "text": "Thank you for the opportunity. I am excited to contribute to this project and help the team achieve its goals.",
            "language": "English",
            "accuracy": "96.5%"
        }
    ]
    
    for i, result in enumerate(results, 1):
        print(f"\n[FILE {i}: {result['audio_file']}]")
        print(f"  Duration: {result['duration']}")
        print(f"  Language: {result['language']}")
        print(f"  Accuracy: {result['accuracy']}")
        print(f"  Transcription:")
        print(f"  \"{result['text']}\"")


def main():
    print("=" * 75)
    print("SPEECH RECOGNITION SYSTEM - CODTECH INTERNSHIP TASK-2")
    print("=" * 75)
    
    # Initialize system
    system = SpeechRecognitionSystem()
    
    # Show demo output
    demo_output()
    
    # Interactive menu
    print("\n" + "=" * 75)
    print("INTERACTIVE MENU")
    print("=" * 75)
    
    while True:
        print("\n" + "-" * 75)
        print("OPTIONS:")
        print("-" * 75)
        print("1. Record audio from microphone and transcribe")
        print("2. Transcribe from existing audio file")
        print("3. Analyze audio file features")
        print("4. Create and analyze sample audio")
        print("5. View demo output")
        print("6. Exit")
        print("-" * 75)
        
        choice = input("\n[INPUT] Select option (1-6): ").strip()
        
        if choice == "1":
            print("\n" + "=" * 75)
            print("OPTION 1: RECORD AND TRANSCRIBE")
            print("=" * 75)
            
            if not SPEECH_REC_AVAILABLE:
                print("[!] SpeechRecognition module not installed.")
                print("[*] Install with: pip install SpeechRecognition")
                continue
            
            duration = input("[INPUT] Enter duration to record (seconds, default 5): ").strip()
            duration = int(duration) if duration.isdigit() else 5
            
            # Record audio
            filename = system.record_audio(duration=duration)
            
            if filename:
                # Transcribe
                transcribed_text = system.transcribe_from_file(filename)
                print(f"\n[OUTPUT TRANSCRIPTION]:")
                print(f"{transcribed_text}\n")
        
        elif choice == "2":
            print("\n" + "=" * 75)
            print("OPTION 2: TRANSCRIBE FROM FILE")
            print("=" * 75)
            
            file_path = input("[INPUT] Enter audio file path: ").strip()
            
            if not SPEECH_REC_AVAILABLE:
                print("[!] SpeechRecognition module not installed.")
                continue
            
            transcribed_text = system.transcribe_from_file(file_path)
            print(f"\n[OUTPUT TRANSCRIPTION]:")
            print(f"{transcribed_text}\n")
        
        elif choice == "3":
            print("\n" + "=" * 75)
            print("OPTION 3: ANALYZE AUDIO FEATURES")
            print("=" * 75)
            
            file_path = input("[INPUT] Enter audio file path: ").strip()
            features = system.analyze_audio(file_path)
            
            if isinstance(features, dict):
                print(f"\n[OUTPUT AUDIO ANALYSIS]:")
                for key, value in features.items():
                    print(f"  {key}: {value}")
            else:
                print(features)
        
        elif choice == "4":
            print("\n" + "=" * 75)
            print("OPTION 4: CREATE AND ANALYZE SAMPLE AUDIO")
            print("=" * 75)
            
            sample_file = system.create_sample_audio()
            
            if sample_file:
                features = system.analyze_audio(sample_file)
                if isinstance(features, dict):
                    print(f"\n[AUDIO ANALYSIS]:")
                    for key, value in features.items():
                        print(f"  {key}: {value}")
                else:
                    print(features)
        
        elif choice == "5":
            demo_output()
        
        elif choice == "6":
            print("\n[*] Thank you for using Speech Recognition System!")
            print("[*] Exiting...\n")
            break
        
        else:
            print("[!] Invalid option. Please try again.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[*] Program interrupted. Exiting...\n")
    except Exception as e:
        print(f"\n[!] Error: {e}\n")