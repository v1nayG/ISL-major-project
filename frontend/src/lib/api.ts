import type { DatasetItem, EvaluationItem, OverviewData, User } from '../types';

export async function fetchOverview(): Promise<OverviewData> {
  const res = await fetch('/api/overview');
  if (!res.ok) throw new Error('Failed to load overview');
  return res.json();
}

export async function fetchEvaluations(): Promise<EvaluationItem[]> {
  const res = await fetch('/api/evaluation');
  if (!res.ok) throw new Error('Failed to load evaluations');
  const data = await res.json();
  return data.evaluations ?? [];
}

export async function fetchDatasets(): Promise<DatasetItem[]> {
  const res = await fetch('/api/dataset');
  if (!res.ok) throw new Error('Failed to load datasets');
  const data = await res.json();
  return data.datasets ?? [];
}

export async function loginUser(email: string, password: string): Promise<User> {
  const res = await fetch('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) throw new Error(data.error || 'Sign in failed');
  return data.user;
}

export async function registerUser(name: string, email: string, password: string): Promise<User> {
  const res = await fetch('/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, email, password }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) throw new Error(data.error || 'Registration failed');
  return data.user;
}

export async function translateText(
  text: string,
  lang: string,
  useWebFallback = true,
): Promise<{ canonical: string; translated: string; lang: string }> {
  const res = await fetch('/api/translate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, lang, use_web_fallback: useWebFallback }),
  });
  if (!res.ok) return { canonical: text, translated: text, lang };
  return res.json();
}

const LANG_BCP47: Record<string, string> = {
  hi: 'hi-IN',
  mr: 'mr-IN',
  kn: 'kn-IN',
  ta: 'ta-IN',
  te: 'te-IN',
  en: 'en-IN',
};

let activeAudio: HTMLAudioElement | null = null;

/** Play real synthesized MP3 from /api/tts, falling back cleanly to browser Web Speech API if offline. */
export async function speakText(text: string, lang: string, rate = 1.0): Promise<void> {
  const cleaned = text.trim();
  if (!cleaned) return;

  if (activeAudio) {
    activeAudio.pause();
    activeAudio = null;
  }

  const slow = rate < 0.88 ? '1' : '0';
  const url = `/api/tts?text=${encodeURIComponent(cleaned)}&lang=${encodeURIComponent(lang)}&slow=${slow}`;
  try {
    const res = await fetch(url);
    if (res.ok) {
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const audio = new Audio(objUrl);
      audio.playbackRate = Math.max(0.75, Math.min(1.35, rate));
      activeAudio = audio;
      audio.onended = () => URL.revokeObjectURL(objUrl);
      await audio.play();
      return;
    }
  } catch {
    // Fallback to browser speechSynthesis below
  }

  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(cleaned);
    utt.lang = LANG_BCP47[lang] ?? 'en-IN';
    utt.rate = Math.max(0.75, Math.min(1.35, rate));
    window.speechSynthesis.speak(utt);
  }
}
