import { useEffect, useState } from 'react';
import { Activity, Hand, Languages, Volume2 } from 'lucide-react';
import { speakText, translateText } from '../lib/api';
import type { OverviewData, PageRoute } from '../types';
import { PillActionButton } from '../components/layout/SiteHeader';

interface LandingPageProps {
  overview: OverviewData | null;
  onNavigate: (page: PageRoute) => void;
}

const DEMO_SIGNS = [
  { raw: 'HELLO', label: 'Hello' },
  { raw: 'THANK_YOU', label: 'Thank you' },
  { raw: 'GOOD_MORNING', label: 'Good morning' },
  { raw: 'I NEED HELP', label: 'I need help' },
  { raw: 'I NEED WATER', label: 'I need water' },
];

const MARQUEE_ITEMS = [
  'Indian Sign Language',
  'Marathi Devanagari',
  'American Sign Language',
  'हिन्दी Voice',
  'मराठी Voice',
  'ಕನ್ನಡ Voice',
  'தமிழ் Voice',
  'తెలుగు Voice',
  'English (India)',
];

const FEATURE_CARDS = [
  {
    icon: Hand,
    text: '131-D wrist-relative, palm-scale normalized two-hand tracking via MediaPipe.',
  },
  {
    icon: Activity,
    text: 'Static MLP for letters & digits paired with a 30-frame 1D-CNN + GRU for word gestures.',
  },
  {
    icon: Languages,
    text: 'Instant phrase and finger-spelled word translation across six Indian & English outputs.',
  },
  {
    icon: Volume2,
    text: 'Non-blocking cached gTTS speech playback with offline pyttsx3 and browser voice support.',
  },
];

/**
 * Pure-white editorial landing page adapted directly from:
 * - shadcnspace/blocks/hero-01 (Hero + BrandSlider marquee + Pill CTA)
 * - shadcnspace/blocks/feature-01 (2-column showcase + 2x2 quiet muted grid)
 */
export function LandingPage({ overview, onNavigate }: LandingPageProps) {
  const [demoRaw, setDemoRaw] = useState<string>('GOOD_MORNING');
  const [demoLang, setDemoLang] = useState<string>('hi');
  const [demoTranslated, setDemoTranslated] = useState<string>('सुप्रभात');
  const [speaking, setSpeaking] = useState<boolean>(false);

  useEffect(() => {
    let cancelled = false;
    translateText(demoRaw, demoLang, true).then((res) => {
      if (!cancelled) setDemoTranslated(res.translated || demoRaw);
    });
    return () => {
      cancelled = true;
    };
  }, [demoRaw, demoLang]);

  const handlePlayDemo = async () => {
    setSpeaking(true);
    try {
      await speakText(demoTranslated, demoLang, 1.0);
    } finally {
      setTimeout(() => setSpeaking(false), 600);
    }
  };

  const islStatic = overview?.evaluations.find((e) => e.id === 'static');
  const islDynamic = overview?.evaluations.find((e) => e.id === 'dynamic');
  const langs = overview?.output_languages ?? [
    { code: 'hi', name: 'Hindi (हिन्दी)' },
    { code: 'mr', name: 'Marathi (मराठी)' },
    { code: 'kn', name: 'Kannada (ಕನ್ನಡ)' },
    { code: 'ta', name: 'Tamil (தமிழ்)' },
    { code: 'te', name: 'Telugu (తెలుగు)' },
    { code: 'en', name: 'English (India)' },
  ];

  return (
    <main id="top" className="bg-white">
      {/* ── Hero Section (shadcnspace/blocks/hero-01) ─────────────────────── */}
      <section className="relative overflow-hidden">
        <div className="relative w-full pt-10 pb-8 md:pt-20 md:pb-12 before:pointer-events-none before:absolute before:inset-x-0 before:top-16 before:-z-10 before:h-full before:rounded-full before:bg-gradient-to-r before:from-sky-100/80 before:via-white before:to-amber-100/80 before:blur-3xl">
          <div className="mx-auto max-w-5xl px-4 sm:px-6">
            <div className="flex flex-col items-center gap-8 text-center">
              <div className="flex flex-col items-center gap-5">
                <h1 className="text-5xl font-medium leading-[1.08] tracking-[-0.025em] text-[#030712] md:text-7xl lg:text-[5.25rem]">
                  Sign language with{' '}
                  <span className="font-serif-italic tracking-tight">live voice</span>
                </h1>
                <p className="max-w-xl text-base leading-relaxed text-neutral-500 sm:text-lg">
                  Recognize static letters and continuous word gestures in real time,
                  translate across six languages, and speak every sentence naturally.
                </p>
              </div>

              <div className="flex flex-col items-center justify-center gap-6 md:flex-row md:gap-8">
                <PillActionButton
                  size="lg"
                  label="Open Studio"
                  onClick={() => onNavigate('studio')}
                />

                <div className="flex items-center gap-3 text-left">
                  <div className="flex -space-x-2">
                    {['hi', 'kn', 'ta', 'en'].map((code) => (
                      <span
                        key={code}
                        className="inline-flex h-9 w-9 items-center justify-center rounded-full border-2 border-white bg-neutral-100 font-mono-tabular text-[11px] font-semibold uppercase text-neutral-700"
                      >
                        {code}
                      </span>
                    ))}
                  </div>
                  <div>
                    <div className="text-sm font-medium text-[#030712]">
                      {islStatic ? `${(islStatic.test_accuracy * 100).toFixed(2)}%` : '99.81%'} static ·{' '}
                      {islDynamic ? `${(islDynamic.test_accuracy * 100).toFixed(2)}%` : '96.55%'} words
                    </div>
                    <div className="text-xs text-neutral-500">
                      ISL, Marathi &amp; ASL · 6 voice languages
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* ── BrandSlider Marquee Strip (hero-01/brand-slider.tsx) ──────── */}
        <div className="mx-auto max-w-5xl px-4 py-6 sm:px-6 md:py-10">
          <div className="flex items-center justify-center gap-4 pb-5">
            <div className="hidden h-px w-36 bg-gradient-to-l from-neutral-300 to-transparent md:block" />
            <p className="text-center text-xs font-medium tracking-wide text-neutral-500">
              Multi-sign recognition &amp; regional speech output
            </p>
            <div className="hidden h-px w-36 bg-gradient-to-r from-neutral-300 to-transparent md:block" />
          </div>

          <div className="sb-marquee-wrap overflow-hidden py-2 [mask-image:linear-gradient(to_right,transparent,black_12%,black_88%,transparent)]">
            <div className="sb-marquee-track gap-10">
              {[...MARQUEE_ITEMS, ...MARQUEE_ITEMS].map((item, i) => (
                <span
                  key={i}
                  className="whitespace-nowrap text-sm font-medium text-neutral-400"
                >
                  {item}
                </span>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* ── Interactive Voice Translation Showcase ──────────────────────── */}
      <section id="demo" className="mx-auto max-w-5xl px-4 py-10 sm:px-6 lg:py-14">
        <div className="rounded-2xl border border-neutral-200 bg-white p-6 sm:p-8">
          <div className="flex flex-col justify-between gap-4 border-b border-neutral-200 pb-5 sm:flex-row sm:items-center">
            <div>
              <span className="text-xs font-medium uppercase tracking-wider text-neutral-400">
                Interactive Preview
              </span>
              <h2 className="mt-1 text-xl font-semibold tracking-tight text-[#030712]">
                Sign-to-voice translation in your selected language
              </h2>
            </div>

            <div className="flex shrink-0 items-center gap-2.5">
              <label
                htmlFor="landing-voice-lang"
                className="whitespace-nowrap text-xs font-medium text-neutral-500"
              >
                Voice language
              </label>
              <select
                id="landing-voice-lang"
                value={demoLang}
                onChange={(e) => setDemoLang(e.target.value)}
                className="h-9 shrink-0 rounded-full border border-neutral-200 bg-neutral-50 px-3.5 text-sm font-medium text-[#030712] outline-none focus:border-neutral-900"
              >
                {langs.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-6 lg:grid-cols-[1.15fr_1fr] lg:items-center">
            <div className="flex flex-wrap gap-2">
              {DEMO_SIGNS.map((s) => {
                const active = demoRaw === s.raw;
                return (
                  <button
                    key={s.raw}
                    type="button"
                    onClick={() => setDemoRaw(s.raw)}
                    className={`cursor-pointer rounded-full border px-4 py-2 text-sm font-medium transition ${
                      active
                        ? 'border-[#030712] bg-[#030712] text-white'
                        : 'border-neutral-200 bg-white text-neutral-600 hover:bg-neutral-50 hover:text-[#030712]'
                    }`}
                  >
                    {s.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center justify-between gap-4 rounded-2xl bg-neutral-100/80 p-5">
              <div className="min-w-0">
                <div className="font-mono-tabular text-[11px] uppercase tracking-wider text-neutral-500">
                  {demoRaw.replace(/_/g, ' ')}
                </div>
                <div className="mt-1 truncate text-2xl font-semibold text-[#030712]">
                  {demoTranslated}
                </div>
              </div>
              <button
                type="button"
                onClick={handlePlayDemo}
                className="inline-flex h-10 shrink-0 cursor-pointer items-center gap-2 rounded-full bg-[#030712] px-4 text-sm font-medium text-white transition hover:bg-neutral-800"
              >
                <Volume2 className="h-4 w-4" />
                <span>{speaking ? 'Playing' : 'Speak'}</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* ── Features Section (shadcnspace/blocks/feature-01) ────────────── */}
      <section id="features" className="mx-auto max-w-6xl px-4 py-14 sm:px-6 lg:py-20">
        <div className="flex flex-col gap-10">
          <div className="flex flex-col items-center justify-between gap-4 text-center md:flex-row md:items-end md:text-left">
            <div className="flex max-w-xl flex-col items-center gap-3 md:items-start">
              <span className="inline-flex items-center rounded-full border border-neutral-200 px-3 py-1 text-xs font-medium text-neutral-600">
                Architecture
              </span>
              <h2 className="text-3xl font-semibold tracking-tight text-[#030712] md:text-4xl">
                Built for calm, accurate recognition
              </h2>
              <p className="text-base text-neutral-500">
                From two-hand landmark extraction to continuous word classification and
                regional speech synthesis.
              </p>
            </div>

            <PillActionButton label="Launch Studio" onClick={() => onNavigate('studio')} />
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            {/* Left Showcase Panel */}
            <div className="flex items-center rounded-2xl bg-gradient-to-br from-neutral-100 via-sky-50/70 to-amber-50/70 p-6 sm:p-12">
              <div className="flex w-full flex-col justify-between gap-10 rounded-xl bg-white p-7 sm:p-9">
                <span className="inline-flex h-10 w-10 items-center justify-center rounded-full bg-neutral-100 font-mono-tabular text-xs font-semibold text-[#030712]">
                  ISL
                </span>
                <h3 className="text-xl font-medium leading-snug text-[#030712] sm:text-2xl">
                  “Hold a letter steady or sign a full word gesture — SignBridge tracks your
                  landmarks, smooths predictions, and speaks in your chosen language.”
                </h3>
                <div className="border-t border-neutral-100 pt-4">
                  <p className="text-sm font-medium text-[#030712]">
                    99.81% Static · 96.55% Dynamic Words
                  </p>
                  <span className="text-xs uppercase tracking-wider text-neutral-500">
                    35 ISL signs · 9 word gestures · 43 Marathi · 26 ASL
                  </span>
                </div>
              </div>
            </div>

            {/* Right 2x2 Clean Muted Grid */}
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
              {FEATURE_CARDS.map((item, idx) => {
                const Icon = item.icon;
                return (
                  <div
                    key={idx}
                    className="flex flex-col justify-between gap-12 rounded-2xl bg-neutral-100 p-7 sm:p-8"
                  >
                    <Icon className="h-7 w-7 text-neutral-600" strokeWidth={1.7} />
                    <p className="text-base font-normal leading-relaxed text-[#030712]">
                      {item.text}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>
    </main>
  );
}
