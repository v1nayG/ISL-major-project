import type { PageRoute } from '../../types';
import { Separator } from '../ui/separator';
import { BrandMark } from './SiteHeader';

interface SiteFooterProps {
  onNavigate: (page: PageRoute) => void;
}

/** Editorial footer adapted directly from shadcnspace/blocks/footer-01/footer.tsx. */
export function SiteFooter({ onNavigate }: SiteFooterProps) {
  return (
    <footer className="border-t border-neutral-200 bg-white py-10">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="flex flex-col gap-10">
          <div className="grid grid-cols-2 gap-x-8 gap-y-10 py-8 sm:grid-cols-4 lg:grid-cols-12">
            <div className="col-span-full lg:col-span-5">
              <div className="flex max-w-sm flex-col gap-4">
                <div className="flex items-center gap-2.5">
                  <BrandMark />
                  <span className="text-base font-semibold tracking-tight text-[#030712]">
                    SignBridge
                  </span>
                </div>
                <p className="text-sm leading-relaxed text-neutral-500">
                  Real-time Indian, Marathi, and American Sign Language recognition with
                  live translation and speech across six languages.
                </p>
              </div>
            </div>

            <div className="hidden lg:col-span-1 lg:block" />

            <div className="col-span-1 lg:col-span-2">
              <p className="mb-3 text-sm font-medium text-[#030712]">Sitemap</p>
              <ul className="flex flex-col gap-2.5 text-sm text-neutral-500">
                <li>
                  <a href="#top" className="hover:text-[#030712]">
                    Home
                  </a>
                </li>
                <li>
                  <a href="#demo" className="hover:text-[#030712]">
                    Live Demo
                  </a>
                </li>
                <li>
                  <a href="#features" className="hover:text-[#030712]">
                    Features
                  </a>
                </li>
                <li>
                  <button
                    type="button"
                    onClick={() => onNavigate('studio')}
                    className="cursor-pointer hover:text-[#030712]"
                  >
                    Open Studio
                  </button>
                </li>
              </ul>
            </div>

            <div className="col-span-1 lg:col-span-2">
              <p className="mb-3 text-sm font-medium text-[#030712]">Models</p>
              <ul className="flex flex-col gap-2.5 text-sm text-neutral-500">
                <li>ISL Static (35 classes)</li>
                <li>ISL Words (9 gestures)</li>
                <li>Marathi (43 classes)</li>
                <li>ASL (26 classes)</li>
              </ul>
            </div>

            <div className="col-span-2 lg:col-span-2">
              <p className="mb-3 text-sm font-medium text-[#030712]">Project</p>
              <ul className="flex flex-col gap-2.5 text-sm text-neutral-500">
                <li>REVA University</li>
                <li>B.Tech CSE Major Project</li>
                <li>
                  <button
                    type="button"
                    onClick={() => onNavigate('auth')}
                    className="cursor-pointer hover:text-[#030712]"
                  >
                    Workspace Sign in
                  </button>
                </li>
              </ul>
            </div>
          </div>

          <Separator orientation="horizontal" />
          <p className="text-center text-xs text-neutral-500">
            © 2026 SignBridge · Real-Time ISL Recognition &amp; Multilingual Speech
          </p>
        </div>
      </div>
    </footer>
  );
}
