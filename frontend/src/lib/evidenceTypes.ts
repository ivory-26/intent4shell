import type { RiskTier, RoutingAction } from "./types";

export interface ReportMeta {
  schema_version?: string;
  contract_version?: string;
  generated_at?: string | null;
  git_sha?: string | null;
  provenance?: string | null;
  seed?: number | null;
  split?: {
    name?: string | null;
    role?: string | null;
    n?: number | null;
    source?: string | null;
  } | null;
}

export interface MetricDelta {
  value: number | null;
  ci_low: number | null;
  ci_high: number | null;
}

export interface ReliabilityBin {
  bin_lower: number;
  bin_upper: number;
  mean_confidence: number | null;
  accuracy: number | null;
  count: number;
  calibrated?: boolean;
}

export interface RiskCoveragePoint {
  threshold: number;
  coverage: number | null;
  accuracy: number | null;
  precision_queue?: number | null;
}

export interface EvalModelBlock {
  label?: string;
  model_version?: string;
  runtime_used?: string;
  metrics: {
    accuracy_top1?: number | null;
    accuracy_top3?: number | null;
    macro_f1?: number | null;
    weighted_f1?: number | null;
    ece15_raw?: number | null;
    ece15_calibrated?: number | null;
    nll?: number | null;
    brier?: number | null;
  };
  calibration?: {
    method?: string;
    temperature?: number | null;
    ece15_raw?: number | null;
    ece15_calibrated?: number | null;
    reliability_bins?: ReliabilityBin[];
  };
  per_tier?: {
    tier: RiskTier;
    n: number;
    recall?: number | null;
    precision?: number | null;
    coverage?: number | null;
    auto_route_precision?: number | null;
    expected_cost?: number | null;
  }[];
  per_queue?: {
    queue_id: string;
    risk_tier: RiskTier;
    n: number;
    recall?: number | null;
    precision?: number | null;
    coverage?: number | null;
    auto_route_precision?: number | null;
    expected_cost?: number | null;
  }[];
  risk_coverage?: {
    points?: RiskCoveragePoint[];
    aurc?: number | null;
    e_aurc?: number | null;
    oracle_aurc?: number | null;
  };
}

export interface EvalSummaryReport extends ReportMeta {
  test_eval_count?: number | null;
  models: {
    baseline: EvalModelBlock;
    tuned: EvalModelBlock;
  };
  deltas?: {
    metrics?: Record<string, MetricDelta | undefined>;
    mcnemar?: {
      statistic?: number | null;
      p_value?: number | null;
      significant?: boolean | null;
    };
  };
  cost?: {
    expected_cost_per_message?: {
      baseline?: MetricDelta;
      tuned?: MetricDelta;
    };
  };
  policy?: {
    tuned?: {
      policy_version?: string | null;
      nested_cv_stability?: {
        n_folds?: number | null;
        seed?: number | null;
        selection_stability?: number | null;
        threshold_intervals?: {
          tier: RiskTier;
          field: string;
          ci_low: number | null;
          ci_high: number | null;
        }[];
      };
    };
    baseline?: {
      policy_version?: string | null;
      nested_cv_stability?: {
        n_folds?: number | null;
        seed?: number | null;
        selection_stability?: number | null;
        threshold_intervals?: {
          tier: RiskTier;
          field: string;
          ci_low: number | null;
          ci_high: number | null;
        }[];
      };
    };
  };
  oos?: {
    probe?: { n?: number | null; synthetic?: boolean };
    detector_bakeoff?: {
      signal: string;
      auroc?: number | null;
      fpr_at_95_tpr?: number | null;
      tpr_at_1_fpr?: number | null;
      recall_at_operating_threshold?: number | null;
      id_flag_rate?: number | null;
    }[];
    operating_threshold?: number | null;
    direction_note?: string;
  };
  headline?: {
    accuracy_top1?: number | null;
    macro_f1?: number | null;
    ece15_calibrated?: number | null;
    expected_cost_per_message?: number | null;
  };
}

export interface AblationRow {
  rung: number;
  name: string;
  additions?: string[];
  status: string;
  metrics?: {
    accuracy_top1?: number | null;
    accuracy_top3?: number | null;
    macro_f1?: number | null;
    weighted_f1?: number | null;
    ece15?: number | null;
    nll?: number | null;
  };
  notes?: string;
}

export interface AblationTableReport extends ReportMeta {
  rows: AblationRow[];
  winner?: {
    selected_rung?: number | null;
    selected_name?: string | null;
    rule?: string | null;
  };
}

export interface TrainingLogEntry {
  rung: number;
  fold?: number;
  epoch: number;
  train_loss?: number | null;
  val_loss?: number | null;
  val_acc?: number | null;
  lr?: number | null;
  epoch_time_s?: number | null;
  gpu?: string | null;
  seed?: number | null;
}

export interface TrainingLogReport extends ReportMeta {
  entries: TrainingLogEntry[];
  runs?: {
    rung: number;
    fold?: number;
    config_path?: string;
    seed?: number;
    gpu?: string;
    status?: string;
    epochs_completed?: number;
    best_val_loss?: number | null;
  }[];
}

export interface AugmentationReport extends ReportMeta {
  applied_to?: string;
  never_on?: string[];
  rate?: {
    target?: number | null;
    realized?: number | null;
  };
  counts?: {
    rows_considered?: number | null;
    rows_augmented?: number | null;
    rows_unchanged?: number | null;
  };
  total_rows_augmented?: number | null;
  examples?: {
    before: string;
    after: string;
    intent: string;
    method: string;
    label_changed?: boolean;
  }[];
}

export interface ErrorRecord {
  sample_id: string;
  text_preview: string;
  true_intent: string;
  true_queue_id?: string;
  true_risk_tier?: RiskTier;
  predicted_intent: string;
  predicted_queue_id?: string;
  predicted_risk_tier?: RiskTier;
  action: RoutingAction;
  p1?: number | null;
  margin?: number | null;
  entropy_norm?: number | null;
  energy_score?: number | null;
  oos_flagged?: boolean;
  cross_queue_conflict?: boolean;
  failure_family: string;
  note?: string;
}

export interface ErrorTaxonomyReport extends ReportMeta {
  records: ErrorRecord[];
  family_counts?: Record<string, number>;
  confusable_pairs?: {
    intent_a: string;
    intent_b: string;
    queue_a?: string;
    queue_b?: string;
    cross_queue_high_count?: number | null;
    oof_count?: number | null;
  }[];
}

export interface K6Stage {
  label: string;
  vus: number;
  duration_s?: number;
  p50_ms?: number | null;
  p90_ms?: number | null;
  p95_ms?: number | null;
  p99_ms?: number | null;
  rps?: number | null;
  requests?: number | null;
  error_rate?: number | null;
  peak_rss_mb?: number | null;
}

export interface K6SummaryReport extends ReportMeta {
  hardware?: {
    cpu_model?: string;
    cores?: number | null;
    ram_gb?: number | null;
    os?: string;
  };
  modes: {
    mode: string;
    runtime: string;
    notes?: string;
    stages: K6Stage[];
  }[];
  capacity?: {
    measured_rps?: {
      mode?: string;
      rps?: number | null;
      replicas_headroom_factor?: number | null;
      source_stage_label?: string;
    };
    projection_assumptions?: {
      escalation_rate?: number | null;
      aht_minutes?: number | null;
    };
    formulas?: Record<string, string>;
  };
}
