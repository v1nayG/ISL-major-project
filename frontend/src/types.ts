export type PageRoute = 'landing' | 'auth' | 'studio';

export interface User {
  name: string;
  email: string;
}

export interface SignLanguageSpec {
  key: string;
  name: string;
  short: string;
  has_static: boolean;
  has_letters?: boolean;
  has_numbers?: boolean;
  has_dynamic: boolean;
  default_output_lang: string;
  static_labels: string[];
  letter_labels?: string[];
  number_labels?: string[];
  dynamic_labels: string[];
}

export interface OutputLanguage {
  code: string;
  name: string;
}

export interface EvaluationItem {
  id: string;
  sign_lang: string;
  sign_lang_name: string;
  short: string;
  kind: 'static' | 'dynamic';
  kind_label: string;
  test_accuracy: number;
  num_classes: number;
  test_samples: number;
  mean_inference_ms: number | null;
  curves_url: string | null;
  confusion_url: string | null;
}

export interface OverviewData {
  ml_available: boolean;
  feature_dim: number;
  seq_len: number;
  conf_threshold: number;
  dwell_seconds: number;
  sign_languages: SignLanguageSpec[];
  output_languages: OutputLanguage[];
  dynamic_words: string[];
  conversational_words: string[];
  evaluations: EvaluationItem[];
}

export interface DatasetItem {
  id: string;
  title: string;
  full_name: string;
  source: string;
  num_classes: number;
  total_samples: number;
  counts: { label: string; count: number }[];
}
