
import { Component, OnInit, ChangeDetectorRef } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';

interface PredictionResult {
  predicted_class: number;
  predicted_class_name: string;
  class_probabilities: Record<string, number>;
  any_readmission_probability: number;
  risk_level: string;
  notice: string;
}

interface DiagnosisInsight {
  code: string;
  category: string;
  early_readmission_rate_pct: number;
  encounter_count?: number;
}

interface MedicationInsight {
  medication: string;
  early_readmission_rate_pct: number;
  encounter_count?: number;
}

interface PatientAnalysis {
  diagnoses: DiagnosisInsight[];
  medications: MedicationInsight[];
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css'
})
export class App implements OnInit {

  private readonly apiUrl = 'http://127.0.0.1:5000/api';

  sampleData: Record<string, any> | null = null;

  result: PredictionResult | null = null;
  patientAnalysis: PatientAnalysis | null = null;
  analysis: any = null;

  loadingSample = false;
  loading = false;
  loadingAnalysis = false;
  loadingSummary = false;

  errorMessage = '';
  analysisError = '';

  // Patient form
  patient: any = {
    age: '',
    gender: '',
    admission_type_id: null,

    time_in_hospital: 1,
    number_inpatient: 0,
    number_emergency: 0,
    number_outpatient: 0,

    diag_1: '',
    diag_2: '',
    diag_3: '',

    insulin: 'No',
    metformin: 'No',
    glipizide: 'No',
    glyburide: 'No',
    glimepiride: 'No',
    pioglitazone: 'No',

    change: 'No',
    diabetesMed: 'No'
  };

  constructor(
    private http: HttpClient,
    private cdr: ChangeDetectorRef
  ) {}

  ngOnInit(): void {
    this.loadSampleData();
    this.loadOverallAnalysis();
  }

  // ==========================================
  // LOAD MODEL INPUT TEMPLATE
  // ==========================================

  loadSampleData(): void {

    this.loadingSample = true;
    this.errorMessage = '';

    this.http.get<Record<string, any>>(
      `${this.apiUrl}/sample`
    ).subscribe({

      next: (data) => {
        this.sampleData = data;
        this.loadingSample = false;
        this.cdr.detectChanges();
      },

      error: (err) => {
        this.sampleData = null;
        this.loadingSample = false;

        this.errorMessage =
          'Could not load model input template. Check that Flask is running.';

        console.error('Sample API error:', err);
        this.cdr.detectChanges();
      }
    });
  }

  // ==========================================
  // LOAD OVERALL MODEL ANALYSIS
  // ==========================================

  loadOverallAnalysis(): void {

    this.loadingSummary = true;

    this.http.get<any>(
      `${this.apiUrl}/analysis/summary`
    ).subscribe({

      next: (data) => {
        this.analysis = data;
        this.loadingSummary = false;

        console.log('Overall analysis:', data);
        console.log('Age group data:', this.getAgeGroupData());

        this.cdr.detectChanges();
      },

      error: (err) => {
        this.analysis = null;
        this.loadingSummary = false;

        console.error('Overall analysis API error:', err);
        this.cdr.detectChanges();
      }
    });
  }

  // ==========================================
  // NORMALIZE AGE GROUP LABELS
  // ==========================================

  private normalizeAgeGroup(value: any): string {

    return String(value ?? '')
      .trim()
      .replace(/[–—]/g, '-')
      .toLowerCase()
      .replace(/\s+/g, '');
  }

  // ==========================================
  // GET PATIENT AGE GROUP
  // ==========================================

  getAgeGroup(): string {

    const age = String(this.patient.age ?? '').trim();

    const ageGroups: Record<string, string> = {

      '[0-10)': 'Under 40',
      '[10-20)': 'Under 40',
      '[20-30)': 'Under 40',
      '[30-40)': 'Under 40',

      '[40-50)': '40-59',
      '[50-60)': '40-59',

      '[60-70)': '60+',
      '[70-80)': '60+',
      '[80-90)': '60+',
      '[90-100)': '60+',

      '0-10': 'Under 40',
      '10-20': 'Under 40',
      '20-30': 'Under 40',
      '30-40': 'Under 40',

      '40-50': '40-59',
      '50-60': '40-59',

      '60-70': '60+',
      '70-80': '60+',
      '80-90': '60+',
      '90-100': '60+'
    };

    const normalizedAge = age.replace(/[–—]/g, '-');

    return ageGroups[age] ||
      ageGroups[normalizedAge] ||
      'Not selected';
  }

  // ==========================================
  // PREDICTION
  // ==========================================

  predict(): void {

    if (this.loading || this.loadingSample) {
      return;
    }

    if (!this.sampleData) {
      this.errorMessage =
        'Model input template is unavailable. Please check Flask.';
      return;
    }

    this.errorMessage = '';
    this.analysisError = '';

    this.result = null;
    this.patientAnalysis = null;

    // Required field validation
    if (
      !this.patient.age ||
      !this.patient.gender ||
      this.patient.admission_type_id === null ||
      !this.patient.diag_1?.trim()
    ) {
      this.errorMessage =
        'Please enter age, gender, admission type and primary diagnosis.';
      return;
    }

    // Numeric validation
    const numericFields = [
      'time_in_hospital',
      'number_inpatient',
      'number_emergency',
      'number_outpatient'
    ];

    for (const field of numericFields) {

      const value = Number(this.patient[field]);

      if (!Number.isFinite(value) || value < 0) {
        this.errorMessage =
          `Please enter a valid non-negative value for ${field}.`;
        return;
      }

      if (!Number.isInteger(value)) {
        this.errorMessage =
          `${field} must be a whole number.`;
        return;
      }
    }

    // Hospital stay validation
    const hospitalDays = Number(this.patient.time_in_hospital);

    if (hospitalDays < 1 || hospitalDays > 14) {
      this.errorMessage =
        'Time in hospital must be between 1 and 14 days.';
      return;
    }

    // Prepare complete model input
    // Uncollected model features currently come from the dataset template.
    const patientPayload: Record<string, any> = {
      ...this.sampleData,
      ...this.patient,

      admission_type_id: Number(this.patient.admission_type_id),
      time_in_hospital: hospitalDays,
      number_inpatient: Number(this.patient.number_inpatient),
      number_emergency: Number(this.patient.number_emergency),
      number_outpatient: Number(this.patient.number_outpatient),

      diag_1: this.patient.diag_1.trim(),
      diag_2: this.patient.diag_2?.trim() || 'Unknown',
      diag_3: this.patient.diag_3?.trim() || 'Unknown'
    };

    this.loading = true;

    this.http.post<PredictionResult>(
      `${this.apiUrl}/predict`,
      patientPayload
    ).subscribe({

      next: (prediction) => {

        this.result = prediction;
        this.loading = false;

        this.cdr.detectChanges();

        // Load diagnosis and medication analysis
        this.loadPatientAnalysis(patientPayload);
      },

      error: (err) => {

        this.loading = false;

        this.errorMessage =
          err.error?.error ||
          `Prediction failed. HTTP status: ${err.status || 'unknown'}.`;

        console.error('Prediction API error:', err);
        this.cdr.detectChanges();
      }
    });
  }

  // ==========================================
  // PATIENT-SPECIFIC ANALYSIS
  // ==========================================

  loadPatientAnalysis(
    patientData: Record<string, any>
  ): void {

    this.loadingAnalysis = true;
    this.patientAnalysis = null;
    this.analysisError = '';

    this.http.post<PatientAnalysis>(
      `${this.apiUrl}/patient-analysis`,
      patientData
    ).subscribe({

      next: (data) => {

        this.patientAnalysis = {
          diagnoses: data.diagnoses || [],
          medications: data.medications || []
        };

        this.loadingAnalysis = false;
        this.cdr.detectChanges();
      },

      error: (err) => {

        this.loadingAnalysis = false;
        this.patientAnalysis = null;

        this.analysisError =
          'Prediction succeeded, but diagnosis and medication analysis could not be loaded.';

        console.error('Patient analysis API error:', err);
        this.cdr.detectChanges();
      }
    });
  }

  // ==========================================
  // CLASS PROBABILITIES
  // ==========================================

  getClassProbability(className: string): number {

    return this.result?.class_probabilities?.[className] ?? 0;
  }

  // ==========================================
  // RISK CLASS
  // ==========================================

  getRiskClass(): string {

    return (this.result?.risk_level || '').toLowerCase();
  }

  // ==========================================
  // GET AGE GROUP DATA FROM BACKEND
  // ==========================================

  private getAgeGroupData(): any[] {

    if (!this.analysis) {
      return [];
    }

    const data =
      this.analysis.age_groups ??
      this.analysis.age_group_metrics ??
      this.analysis.metrics?.age_groups ??
      [];

    return Array.isArray(data) ? data : [];
  }

  // ==========================================
  // AGE-GROUP PERFORMANCE
  // ==========================================

  getAgeGroupMetrics(): any {

    const ageGroup = this.getAgeGroup();

    if (ageGroup === 'Not selected') {
      return null;
    }

    const ageGroupData = this.getAgeGroupData();

    return ageGroupData.find((item: any) => {

      return this.normalizeAgeGroup(item.age_group) ===
        this.normalizeAgeGroup(ageGroup);

    }) ?? null;
  }

  // ==========================================
  // DIAGNOSIS INSIGHTS
  // ==========================================

  get diagnosisInsights(): DiagnosisInsight[] {

    return this.patientAnalysis?.diagnoses ?? [];
  }

  getDiagnosisCategory(code: string): DiagnosisInsight | null {

    return this.diagnosisInsights.find(
      (item) => String(item.code) === String(code)
    ) ?? null;
  }

  // ==========================================
  // MEDICATION INSIGHTS
  // ==========================================

  get medicationInsights(): MedicationInsight[] {

    return this.patientAnalysis?.medications ?? [];
  }

  // ==========================================
  // OVERALL MODEL METRICS
  // ==========================================

  get overallMetrics(): any {

    return this.analysis?.overall_metrics ?? null;
  }
}
