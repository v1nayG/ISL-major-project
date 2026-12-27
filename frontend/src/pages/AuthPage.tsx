import { useState, type FormEvent } from 'react';
import { Lock, UserCheck } from 'lucide-react';
import { loginUser, registerUser } from '../lib/api';
import type { OverviewData, PageRoute, User } from '../types';
import { Badge } from '../components/ui/badge';
import { Button } from '../components/ui/button';
import { SegmentedControl } from '../components/ui/segmented-control';
import { Separator } from '../components/ui/separator';
import { TextField } from '../components/ui/text-field';

interface AuthPageProps {
  overview: OverviewData | null;
  onAuthSuccess: (user: User) => void;
  onNavigate: (page: PageRoute) => void;
}

/**
 * 50/50 split-screen pure-white authentication view adapted from 21st.dev sign-in-3 (@diarmuradi)
 * using affectUI Clean TextField, Button, SegmentedControl, and Separator primitives.
 */
export function AuthPage({ overview, onAuthSuccess, onNavigate }: AuthPageProps) {
  const [mode, setMode] = useState<'signin' | 'signup'>('signin');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirm, setConfirm] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      if (mode === 'signin') {
        const user = await loginUser(email, password);
        onAuthSuccess(user);
        onNavigate('studio');
      } else {
        if (password !== confirm) {
          setError('Passwords do not match.');
          setLoading(false);
          return;
        }
        const user = await registerUser(name, email, password);
        onAuthSuccess(user);
        onNavigate('studio');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setLoading(false);
    }
  };

  const islStatic = overview?.evaluations.find((e) => e.id === 'static');
  const islDynamic = overview?.evaluations.find((e) => e.id === 'dynamic');

  return (
    <main className="mx-auto grid min-h-[calc(100dvh-3.5rem)] w-full max-w-6xl grid-cols-1 items-center bg-white lg:grid-cols-2 lg:gap-6 lg:px-6 lg:py-6">
      {/* Left Pane — Clean Single-Column Form */}
      <div className="flex flex-col items-center justify-center px-4 py-8 sm:px-8">
        <div className="w-full max-w-sm space-y-6">
          <div className="flex flex-col items-center text-center">
            <div className="mb-4 inline-flex h-12 w-12 items-center justify-center rounded-full border border-neutral-200 bg-neutral-50 text-neutral-900">
              <Lock className="h-5 w-5" />
            </div>
            <h1 className="text-2xl font-semibold tracking-tight text-neutral-950">
              {mode === 'signin' ? 'Sign in to SignBridge' : 'Create your account'}
            </h1>
            <p className="mt-1.5 text-sm text-neutral-500">
              Access the real-time sign recognition studio and evaluation dashboard.
            </p>
          </div>

          <SegmentedControl<'signin' | 'signup'>
            variant="tray"
            fullWidth
            size="md"
            value={mode}
            onChange={(val) => {
              setMode(val);
              setError(null);
            }}
            options={[
              { value: 'signin', label: 'Sign in' },
              { value: 'signup', label: 'Create account' },
            ]}
          />

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'signup' && (
              <TextField
                label="Full name"
                size="lg"
                placeholder="Vinay G"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            )}

            <TextField
              label="Email"
              type="email"
              size="lg"
              placeholder="you@example.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />

            <TextField
              label="Password"
              type="password"
              size="lg"
              placeholder={mode === 'signin' ? 'Enter your password' : 'Minimum 6 characters'}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />

            {mode === 'signup' && (
              <TextField
                label="Confirm password"
                type="password"
                size="lg"
                placeholder="Re-enter your password"
                value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
                required
              />
            )}

            {error && (
              <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs font-medium text-red-700">
                {error}
              </div>
            )}

            <Button
              type="submit"
              variant="primary"
              size="lg"
              loading={loading}
              style={{ width: '100%' }}
            >
              {mode === 'signin' ? 'Sign in' : 'Create account'}
            </Button>
          </form>

          <Separator label="or" />

          <Button
            variant="secondary"
            size="lg"
            icon={<UserCheck className="h-4 w-4" />}
            style={{ width: '100%' }}
            onClick={() => {
              onAuthSuccess({ name: 'Guest', email: 'guest@local' });
              onNavigate('studio');
            }}
          >
            Continue as Guest
          </Button>
        </div>
      </div>

      {/* Right Pane — Neutral White/Gray Showcase Card (21st.dev sign-in-3) */}
      <div className="hidden lg:flex flex-col justify-between gap-10 rounded-2xl border border-neutral-200 bg-neutral-50 p-8">
        <div className="flex items-center justify-between">
          <Badge tone="neutral" size="md">
            REVA University · Major Project
          </Badge>
          <span className="font-mono-tabular text-xs text-neutral-500">
            Local PBKDF2 Auth
          </span>
        </div>

        <div className="space-y-6">
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl border border-neutral-200 bg-white p-4">
              <div className="text-xs text-neutral-500">ISL Static Signs</div>
              <div className="font-mono-tabular mt-1 text-2xl font-semibold text-neutral-950">
                {islStatic ? `${(islStatic.test_accuracy * 100).toFixed(2)}%` : '99.81%'}
              </div>
              <div className="mt-1 text-xs text-neutral-500">35 letters &amp; digits</div>
            </div>
            <div className="rounded-xl border border-neutral-200 bg-white p-4">
              <div className="text-xs text-neutral-500">ISL Word Gestures</div>
              <div className="font-mono-tabular mt-1 text-2xl font-semibold text-neutral-950">
                {islDynamic ? `${(islDynamic.test_accuracy * 100).toFixed(2)}%` : '96.55%'}
              </div>
              <div className="mt-1 text-xs text-neutral-500">9 continuous words</div>
            </div>
          </div>

          <blockquote className="space-y-3 border-t border-neutral-200 pt-6">
            <p className="text-lg font-medium leading-relaxed text-neutral-800">
              “Hold a letter steady or perform a word gesture — SignBridge normalizes your
              hand landmarks, builds a clean sentence, and speaks it naturally in Hindi,
              Marathi, Kannada, Tamil, Telugu, or English.”
            </p>
            <footer className="text-xs text-neutral-500">
              SignBridge Studio · Real-Time Sign-to-Voice Pipeline
            </footer>
          </blockquote>
        </div>
      </div>
    </main>
  );
}
