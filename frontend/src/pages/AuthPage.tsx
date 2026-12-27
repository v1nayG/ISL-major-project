import { useState, type FormEvent } from 'react';
import { UserCheck } from 'lucide-react';
import { loginUser, registerUser } from '../lib/api';
import type { PageRoute, User } from '../types';
import { BrandMark } from '../components/layout/SiteHeader';
import { Separator } from '../components/ui/separator';

interface AuthPageProps {
  onAuthSuccess: (user: User) => void;
  onNavigate: (page: PageRoute) => void;
}

/**
 * Clean centered authentication view adapted directly from shadcnspace/blocks/login-01/login.tsx
 * on a pure light/white canvas with subtle geometric ring backdrop.
 */
export function AuthPage({ onAuthSuccess, onNavigate }: AuthPageProps) {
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

  return (
    <main className="relative flex min-h-[calc(100dvh-5rem)] items-center justify-center overflow-hidden bg-neutral-50/70 px-4 py-10">
      {/* Subtle geometric circle rings from shadcnspace/login-01 */}
      <div className="pointer-events-none absolute inset-0 hidden overflow-hidden md:block">
        <div className="absolute top-0 right-0 h-[760px] w-[760px] translate-x-1/3 -translate-y-1/3 rounded-full border border-neutral-200/70 bg-white/40" />
        <div className="absolute top-0 right-0 h-[480px] w-[480px] translate-x-1/3 -translate-y-1/3 rounded-full border border-neutral-200/80 bg-white/80" />
      </div>

      <div className="relative z-10 w-full max-w-md rounded-2xl border border-neutral-200 bg-white p-7 shadow-xs sm:p-10">
        <div className="flex flex-col items-center gap-3 text-center">
          <BrandMark />
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-[#030712]">
              {mode === 'signin' ? 'Welcome to SignBridge' : 'Create your account'}
            </h1>
            <p className="mt-1 text-sm text-neutral-500">
              {mode === 'signin'
                ? 'Sign in to access the live translation studio'
                : 'Register a local workspace profile'}
            </p>
          </div>
        </div>

        {/* Clean pill mode toggle */}
        <div className="mt-6 grid grid-cols-2 rounded-full bg-neutral-100 p-1">
          <button
            type="button"
            onClick={() => {
              setMode('signin');
              setError(null);
            }}
            className={`cursor-pointer rounded-full py-1.5 text-sm font-medium transition ${
              mode === 'signin'
                ? 'bg-white text-[#030712] shadow-xs'
                : 'text-neutral-500 hover:text-[#030712]'
            }`}
          >
            Sign in
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('signup');
              setError(null);
            }}
            className={`cursor-pointer rounded-full py-1.5 text-sm font-medium transition ${
              mode === 'signup'
                ? 'bg-white text-[#030712] shadow-xs'
                : 'text-neutral-500 hover:text-[#030712]'
            }`}
          >
            Create account
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-6 space-y-4">
          {mode === 'signup' && (
            <div className="space-y-1.5">
              <label htmlFor="auth-name" className="block text-sm font-normal text-neutral-500">
                Full name*
              </label>
              <input
                id="auth-name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Vinay G"
                required
                className="h-10 w-full rounded-lg border border-neutral-200 bg-white px-3 text-sm text-[#030712] shadow-2xs outline-none transition focus:border-[#030712]"
              />
            </div>
          )}

          <div className="space-y-1.5">
            <label htmlFor="auth-email" className="block text-sm font-normal text-neutral-500">
              Email*
            </label>
            <input
              id="auth-email"
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              required
              className="h-10 w-full rounded-lg border border-neutral-200 bg-white px-3 text-sm text-[#030712] shadow-2xs outline-none transition focus:border-[#030712]"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor="auth-pass" className="block text-sm font-normal text-neutral-500">
              Password*
            </label>
            <input
              id="auth-pass"
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === 'signin' ? 'Enter your password' : 'Minimum 6 characters'}
              required
              className="h-10 w-full rounded-lg border border-neutral-200 bg-white px-3 text-sm text-[#030712] shadow-2xs outline-none transition focus:border-[#030712]"
            />
          </div>

          {mode === 'signup' && (
            <div className="space-y-1.5">
              <label htmlFor="auth-confirm" className="block text-sm font-normal text-neutral-500">
                Confirm password*
              </label>
              <input
                id="auth-confirm"
                type="password"
                value={confirm}
                onChange={(e) => setConfirm(e.target.value)}
                placeholder="Re-enter your password"
                required
                className="h-10 w-full rounded-lg border border-neutral-200 bg-white px-3 text-sm text-[#030712] shadow-2xs outline-none transition focus:border-[#030712]"
              />
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs font-medium text-red-700">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="h-10 w-full cursor-pointer rounded-full bg-[#030712] text-sm font-medium text-white transition hover:bg-neutral-800 disabled:opacity-50"
          >
            {loading ? 'Please wait...' : mode === 'signin' ? 'Sign in' : 'Create account'}
          </button>
        </form>

        <div className="my-5">
          <Separator label="or" />
        </div>

        <button
          type="button"
          onClick={() => {
            onAuthSuccess({ name: 'Guest', email: 'guest@local' });
            onNavigate('studio');
          }}
          className="flex h-10 w-full cursor-pointer items-center justify-center gap-2 rounded-full border border-neutral-200 bg-white text-sm font-medium text-[#030712] transition hover:bg-neutral-50"
        >
          <UserCheck className="h-4 w-4 text-neutral-500" />
          <span>Continue as Guest</span>
        </button>
      </div>
    </main>
  );
}
