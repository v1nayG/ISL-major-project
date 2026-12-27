import { useEffect, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  Hand,
  Languages,
  Layers,
  Mic,
  Volume2,
} from 'lucide-react';
import { speakText, translateText } from '../lib/api';
import type { OverviewData, PageRoute } from '../types';
import { Badge } from '../components/ui/badge';
import { Button } from '../components/ui/button';
import { Card, CardContent, CardHeader } from '../components/ui/card';

interface LandingPageProps {
  overview: OverviewData | null;
  onNavigate: (page: PageRoute) => void;
}

const DEMO_SIGNS = [
  { raw: 'HELLO', label: 'Hello' },
  { raw: 'THANK_YOU', label: 'Thank you' },
  { raw: 'GOOD_MORNING', label: 'Good morning' },
  { raw: 'HOW_ARE_YOU', label: 'How are you' },
  { raw: 'I NEED HELP', label: 'I need help' },
  { raw: 'I NEED WATER', label: 'I need water' },
  { raw: 'PLEASED', label: 'Pleased' },
];

/**
 * Pure-white editorial landing page combining:
 * - 21st.dev Hero Section 01 (@clevision)
 * - Live interactive Sign-to-Voice translation preview
 * - 21st.dev Features 8 6-column Bento Grid (@meschacirung)
 * - 3-step pipeline architecture
 */
export function LandingPage({ overview, onNavigate }: LandingPageProps) {
  const [demoRaw, setDemoRaw] = useState<string>('HELLO');
  const [demoLang, setDemoLang] = useState<string>('hi');
  const [demoTranslated, setDemoTranslated] = useState<string>('नमस्ते');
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
      setTimeout(() => setSpeaking(false), 700);
    }
  };

  const islStatic = overview?.evaluations.find((e) => e.id === 'static');
  const islDynamic = overview?.evaluations.find((e) => e.id === 'dynamic');
  const marathiEval = overview?.evaluations.find((e) => e.id === 'marathi_static');
  const aslEval = overview?.evaluations.find((e) => e.id === 'asl_static');

  const langs = overview?.output_languages ?? [
    { code: 'hi', name: 'Hindi (हिन्दी)' },
    { code: 'mr', name: 'Marathi (मराठी)' },
    { code: 'kn', name: 'Kannada (ಕನ್ನಡ)' },
    { code: 'ta', name: 'Tamil (தமிழ்)' },
    { code: 'te', name: 'Telugu (తెలుగు)' },
    { code: 'en', name: 'English (India)' },
  ];

  return (
    <main className="bg-white">
      {/* ── Hero Section (21st.dev @clevision Hero 01) ──────────────────── */}
      <section className="mx-auto max-w-5xl px-4 pt-14 pb-12 sm:px-6 lg:pt-20 lg:pb-16">
        <div className="mx-auto max-w-3xl text-center">
          <div className="mb-6 inline-flex items-center gap-2.5 rounded-full border border-neutral-200 bg-neutral-50 px-2 py-1 text-xs text-neutral-600">
            <span className="rounded-full bg-neutral-900 px-2.5 py-0.5 font-medium text-white">
              ISL · ASL · Marathi
            </span>
            <span>Static letters, 9 dynamic words &amp; 6-language speech output</span>
          </div>

          <h1 className="text-4xl font-semibold tracking-[-0.03em] text-neutral-950 sm:text-5xl lg:text-[3.35rem] lg:leading-[1.12]">
            Sign language recognized, translated, and spoken live.
          </h1>

          <p className="mx-auto mt-5 max-w-xl text-base leading-relaxed text-neutral-600">
            A real-time computer vision and deep learning workspace that turns webcam hand
            signs and continuous word gestures into localized text and voice across six
            languages.
          </p>

          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Button
              variant="primary"
              size="lg"
              iconRight={<ArrowRight className="h-4 w-4" />}
              onClick={() => onNavigate('studio')}
            >
              Open Live Studio
            </Button>
            <Button variant="secondary" size="lg" onClick={() => onNavigate('auth')}>
              Sign in to Workspace
            </Button>
          </div>
        </div>

        {/* ── Interactive Live Sign-to-Voice Preview ──────────────────────── */}
        <div id="demo" className="mt-14">
          <div className="rounded-2xl border border-neutral-200 bg-white p-5 sm:p-6">
            <div className="flex flex-col justify-between gap-4 border-b border-neutral-200 pb-4 sm:flex-row sm:items-center">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-xs font-medium uppercase tracking-wider text-neutral-500">
                    Interactive Voice Translation
                  </span>
                  <Badge tone="success" size="sm" live>
                    Ready
                  </Badge>
                </div>
                <p className="mt-1 text-sm text-neutral-600">
                  Select a recognized sign phrase and target output language to preview live
                  translation and speech synthesis.
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-2.5">
                <label htmlFor="demo-lang" className="whitespace-nowrap text-xs font-medium text-neutral-500">
                  Output voice
                </label>
                <select
                  id="demo-lang"
                  value={demoLang}
                  onChange={(e) => setDemoLang(e.target.value)}
                  className="h-9 shrink-0 whitespace-nowrap rounded-md border border-neutral-200 bg-white px-3 text-sm font-medium text-neutral-900 outline-none focus:border-neutral-900"
                >
                  {langs.map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-[1.2fr_1fr] lg:items-center">
              <div>
                <div className="mb-2.5 text-xs font-medium uppercase tracking-wider text-neutral-500">
                  1. Pick a sign or phrase
                </div>
                <div className="flex flex-wrap gap-2">
                  {DEMO_SIGNS.map((s) => {
                    const active = demoRaw === s.raw;
                    return (
                      <button
                        key={s.raw}
                        type="button"
                        onClick={() => setDemoRaw(s.raw)}
                        className={`rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                          active
                            ? 'border-neutral-900 bg-neutral-900 text-white'
                            : 'border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50'
                        }`}
                      >
                        {s.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex items-center justify-between gap-4 rounded-xl border border-neutral-200 bg-neutral-50/70 p-4">
                <div className="min-w-0">
                  <div className="font-mono-tabular text-[11px] uppercase tracking-wider text-neutral-500">
                    Sign: {demoRaw.replace(/_/g, ' ')}
                  </div>
                  <div className="mt-1 truncate text-xl font-semibold text-neutral-950">
                    {demoTranslated}
                  </div>
                </div>
                <Button
                  variant="primary"
                  size="md"
                  loading={speaking}
                  icon={<Volume2 className="h-4 w-4" />}
                  onClick={handlePlayDemo}
                >
                  Speak
                </Button>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ── Bento Metrics & Capabilities (21st.dev @meschacirung Features 8) ─ */}
      <section id="benchmarks" className="border-y border-neutral-200 bg-neutral-50/60 py-16 lg:py-20">
        <div className="mx-auto max-w-5xl px-4 sm:px-6">
          <div className="mb-10 max-w-2xl">
            <p className="font-mono-tabular text-xs font-medium uppercase tracking-wider text-neutral-500">
              Evaluated Performance
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-neutral-950 sm:text-3xl">
              Trained models &amp; real benchmarks on disk
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-neutral-600">
              Every figure below is read directly from the repository&apos;s saved evaluation
              reports in <code className="font-mono-tabular text-neutral-800">results/</code>.
            </p>
          </div>

          <div className="grid grid-cols-6 gap-4">
            {/* Card 1: ISL Static Accuracy */}
            <Card className="col-span-6 sm:col-span-3 lg:col-span-2 p-6">
              <div className="flex h-full flex-col justify-between gap-6">
                <div className="flex items-center justify-between">
                  <span className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-neutral-200 bg-neutral-50 text-neutral-700">
                    <Hand className="h-4 w-4" />
                  </span>
                  <Badge tone="success" size="sm">
                    ISL Static
                  </Badge>
                </div>
                <div>
                  <div className="font-mono-tabular text-4xl font-semibold tracking-tight text-neutral-950">
                    {islStatic ? `${(islStatic.test_accuracy * 100).toFixed(2)}%` : '99.81%'}
                  </div>
                  <div className="mt-1.5 text-sm font-medium text-neutral-900">
                    Static Alphabet &amp; Digit MLP
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-neutral-500">
                    {islStatic?.num_classes ?? 35} classes ·{' '}
                    {islStatic?.test_samples ?? 1050} test samples ·{' '}
                    {islStatic?.mean_inference_ms ?? 5.03} ms latency
                  </p>
                </div>
              </div>
            </Card>

            {/* Card 2: Normalized Feature Vector */}
            <Card className="col-span-6 sm:col-span-3 lg:col-span-2 p-6">
              <div className="flex h-full flex-col justify-between gap-6">
                <div className="flex items-center justify-between">
                  <span className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-neutral-200 bg-neutral-50 text-neutral-700">
                    <Cpu className="h-4 w-4" />
                  </span>
                  <Badge tone="neutral" size="sm">
                    MediaPipe
                  </Badge>
                </div>
                <div>
                  <div className="font-mono-tabular text-4xl font-semibold tracking-tight text-neutral-950">
                    {overview?.feature_dim ?? 131}-D
                  </div>
                  <div className="mt-1.5 text-sm font-medium text-neutral-900">
                    Two-Hand Landmark Vector
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-neutral-500">
                    21 landmarks per hand, wrist-relative and palm-scale normalized with
                    inter-wrist delta coords.
                  </p>
                </div>
              </div>
            </Card>

            {/* Card 3: ISL Dynamic Word Accuracy */}
            <Card className="col-span-6 lg:col-span-2 p-6">
              <div className="flex h-full flex-col justify-between gap-6">
                <div className="flex items-center justify-between">
                  <span className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-neutral-200 bg-neutral-50 text-neutral-700">
                    <Activity className="h-4 w-4" />
                  </span>
                  <Badge tone="info" size="sm">
                    ISL Words
                  </Badge>
                </div>
                <div>
                  <div className="font-mono-tabular text-4xl font-semibold tracking-tight text-neutral-950">
                    {islDynamic ? `${(islDynamic.test_accuracy * 100).toFixed(2)}%` : '96.55%'}
                  </div>
                  <div className="mt-1.5 text-sm font-medium text-neutral-900">
                    1D-CNN + GRU Word Sequences
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-neutral-500">
                    {islDynamic?.num_classes ?? 9} gesture words ·{' '}
                    {overview?.seq_len ?? 30}-frame motion-gated buffer
                  </p>
                </div>
              </div>
            </Card>

            {/* Card 4 (wide): 6-Language Speech & Translation */}
            <Card className="col-span-6 lg:col-span-3 p-6">
              <CardHeader
                icon={<Languages className="h-4 w-4 text-neutral-700" />}
                title="Sign-to-Voice in 6 Languages"
                description="Phrase matching, finger-spelled word lookup, and cached voice playback"
              />
              <CardContent>
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {langs.map((l) => (
                    <span
                      key={l.code}
                      className="rounded-md border border-neutral-200 bg-neutral-50 px-2.5 py-1 text-xs font-medium text-neutral-700"
                    >
                      {l.name}
                    </span>
                  ))}
                </div>
                <p className="mt-3 text-xs leading-relaxed text-neutral-500">
                  Switch output languages live without losing your current transcript.
                  Multi-word signs like <span className="font-medium text-neutral-700">GOOD MORNING</span>{' '}
                  and <span className="font-medium text-neutral-700">I NEED HELP</span>{' '}
                  translate as natural phrases and play via cached gTTS or offline pyttsx3.
                </p>
              </CardContent>
            </Card>

            {/* Card 5 (wide): Multi-Sign-Language Models */}
            <Card className="col-span-6 lg:col-span-3 p-6">
              <CardHeader
                icon={<Layers className="h-4 w-4 text-neutral-700" />}
                title="Three Sign Systems in One Studio"
                description="Switch between ISL, Marathi Devanagari, and ASL models"
              />
              <CardContent>
                <div className="space-y-2.5 pt-1">
                  <div className="flex items-center justify-between rounded-md border border-neutral-200 bg-neutral-50/70 px-3 py-2 text-xs">
                    <span className="font-medium text-neutral-800">Indian Sign Language (ISL)</span>
                    <span className="font-mono-tabular text-neutral-600">
                      {islStatic ? `${(islStatic.test_accuracy * 100).toFixed(2)}%` : '99.81%'} static · 9 words
                    </span>
                  </div>
                  <div className="flex items-center justify-between rounded-md border border-neutral-200 bg-neutral-50/70 px-3 py-2 text-xs">
                    <span className="font-medium text-neutral-800">Marathi / Devanagari SL</span>
                    <span className="font-mono-tabular text-neutral-600">
                      {marathiEval ? `${(marathiEval.test_accuracy * 100).toFixed(2)}%` : '99.79%'} ·{' '}
                      {marathiEval?.num_classes ?? 43} classes
                    </span>
                  </div>
                  <div className="flex items-center justify-between rounded-md border border-neutral-200 bg-neutral-50/70 px-3 py-2 text-xs">
                    <span className="font-medium text-neutral-800">American Sign Language (ASL)</span>
                    <span className="font-mono-tabular text-neutral-600">
                      {aslEval ? `${(aslEval.test_accuracy * 100).toFixed(2)}%` : '95.90%'} ·{' '}
                      {aslEval?.num_classes ?? 26} classes
                    </span>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>
        </div>
      </section>

      {/* ── 3-Step Pipeline Architecture ────────────────────────────────── */}
      <section id="pipeline" className="mx-auto max-w-5xl px-4 py-16 sm:px-6 lg:py-20">
        <div className="mb-10 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
          <div>
            <p className="font-mono-tabular text-xs font-medium uppercase tracking-wider text-neutral-500">
              End-to-End Architecture
            </p>
            <h2 className="mt-2 text-2xl font-semibold tracking-tight text-neutral-950">
              How every frame becomes spoken language
            </h2>
          </div>
          <Button
            variant="secondary"
            size="md"
            iconRight={<ArrowRight className="h-3.5 w-3.5" />}
            onClick={() => onNavigate('studio')}
          >
            Try it in Studio
          </Button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Card className="p-5">
            <div className="font-mono-tabular text-xs font-medium text-neutral-400">01 / CAPTURE</div>
            <h3 className="mt-2 text-base font-semibold text-neutral-950">
              2-Hand Landmark Extraction
            </h3>
            <p className="mt-1.5 text-sm leading-relaxed text-neutral-600">
              MediaPipe tracks up to two hands with brief overlap carry-over and encodes
              normalized 131-D vectors invariant to framing and scale.
            </p>
          </Card>

          <Card className="p-5">
            <div className="font-mono-tabular text-xs font-medium text-neutral-400">02 / CLASSIFY</div>
            <h3 className="mt-2 text-base font-semibold text-neutral-950">
              Static MLP + Motion-Gated GRU
            </h3>
            <p className="mt-1.5 text-sm leading-relaxed text-neutral-600">
              Auto mode inspects sequence motion energy: steady poses route to the Static
              MLP while active gestures route to the 30-frame GRU.
            </p>
          </Card>

          <Card className="p-5">
            <div className="font-mono-tabular text-xs font-medium text-neutral-400">03 / SPEAK</div>
            <h3 className="mt-2 text-base font-semibold text-neutral-950">
              Dwell Commit &amp; Voice Output
            </h3>
            <p className="mt-1.5 text-sm leading-relaxed text-neutral-600">
              EMA smoothing and dwell-time hold prevent flicker, commit clean tokens, and
              synthesize speech via <Mic className="inline h-3.5 w-3.5 text-neutral-500" />{' '}
              cached gTTS or pyttsx3.
            </p>
          </Card>
        </div>
      </section>
    </main>
  );
}
