import type { PageRoute } from '../../types';
import { BrandMark } from './SiteHeader';

interface SiteFooterProps {
  onNavigate: (page: PageRoute) => void;
}

/** Editorial white footer adapted from 21st.dev Footer 7 (@shadcnblockscom). */
export function SiteFooter({ onNavigate }: SiteFooterProps) {
  return (
    <footer className="border-t border-neutral-200 bg-white">
      <div className="mx-auto max-w-6xl px-4 py-14 sm:px-6 lg:py-16">
        <div className="flex flex-col justify-between gap-10 lg:flex-row lg:items-start">
          <div className="max-w-xs space-y-3">
            <div className="flex items-center gap-2.5">
              <BrandMark />
              <span className="text-base font-semibold tracking-tight text-neutral-950">
                SignBridge
              </span>
            </div>
            <p className="text-sm leading-relaxed text-neutral-500">
              Real-time Indian, Marathi, and American Sign Language recognition with
              multilingual text translation and cached speech output.
            </p>
          </div>

          <div className="grid w-full max-w-2xl grid-cols-2 gap-8 sm:grid-cols-3">
            <div>
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Workspace
              </h3>
              <ul className="space-y-2.5 text-sm text-neutral-500">
                <li>
                  <button
                    type="button"
                    onClick={() => onNavigate('studio')}
                    className="hover:text-neutral-900 transition-colors"
                  >
                    Live Studio
                  </button>
                </li>
                <li>
                  <a href="#demo" className="hover:text-neutral-900 transition-colors">
                    Voice Translator Demo
                  </a>
                </li>
                <li>
                  <button
                    type="button"
                    onClick={() => onNavigate('auth')}
                    className="hover:text-neutral-900 transition-colors"
                  >
                    Account Access
                  </button>
                </li>
              </ul>
            </div>

            <div>
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Models
              </h3>
              <ul className="space-y-2.5 text-sm text-neutral-500">
                <li>ISL Static MLP (35 classes)</li>
                <li>ISL Word GRU (9 gestures)</li>
                <li>Marathi Devanagari (43 classes)</li>
                <li>ASL Alphabet (26 classes)</li>
              </ul>
            </div>

            <div>
              <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-neutral-900">
                Output Voices
              </h3>
              <ul className="space-y-2.5 text-sm text-neutral-500">
                <li>Hindi &amp; Marathi</li>
                <li>Kannada &amp; Tamil</li>
                <li>Telugu &amp; English (India)</li>
                <li>gTTS + pyttsx3 Offline</li>
              </ul>
            </div>
          </div>
        </div>

        <div className="mt-12 flex flex-col justify-between gap-4 border-t border-neutral-200 pt-6 text-xs text-neutral-500 sm:flex-row sm:items-center">
          <p>REVA University — Major Project (B.Tech CSE) · SignBridge</p>
          <p className="font-mono-tabular">OpenCV · MediaPipe · TensorFlow · 131-D Landmarks</p>
        </div>
      </div>
    </footer>
  );
}
