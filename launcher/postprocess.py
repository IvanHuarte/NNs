"""The post-processing scripts offered by the launcher (docs/08)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    label: str
    script: str
    args: tuple
    each: str
    description: str

    def step(self):
        return {"script": self.script, "args": list(self.args), "each": self.each}


STATE = ("--state", "best_energy")

PRESETS = {
    "reeval": Preset(
        "Reevaluar la energía",
        "autoplots/reeval.py",
        ("{results}", "--mode", "best_energy", "--samples", "8192"),
        "run",
        "E ± error, varianza y V-score con muestras nuevas (el mejor del keeper "
        "está sesgado a la baja)",
    ),
    "correlations": Preset(
        "Correlaciones y factores de estructura",
        "autoplots/measure_correlations.py",
        ("{run}", *STATE, "--samples", "8192"),
        "run",
        "C(r), dímeros, S(q), m² y los cocientes R; figura, .json y .npz",
    ),
    "phases": Preset(
        "Histograma de fases",
        "autoplots/plot_phase_histogram.py",
        ("{run}", *STATE, "--samples", "8192"),
        "run",
        "arg ψ en las muestras y acuerdo con las reglas de signo",
    ),
    "qgt": Preset(
        "Espectro de la matriz S",
        "autoplots/measure_qgt.py",
        ("{run}", *STATE, "--samples", "4096"),
        "run",
        "Autovalores y rango efectivo; RAM: 16 × muestras × parámetros bytes",
    ),
    "attention": Preset(
        "Mapas de atención",
        "autoplots/plot_attention.py",
        ("{run}", *STATE),
        "run",
        "ViT2D: alcance de cada cabeza; CvT3: kernels de Q, K y V",
    ),
    "trace": Preset(
        "Curva de energía",
        "autoplots/aplot.py",
        (
            *("trace", "y=E_site_spin", "smooth=50", "sched=1"),
            *("-d", "{write_folder}", "-o", "{write_folder}Figures"),
        ),
        "once",
        "Energía por sitio, lr y diag_shift de todos los runs del trabajo",
    ),
    "table": Preset(
        "Tabla de resultados",
        "autoplots/aplot.py",
        (
            *("table", "sort=E50", "fmt=md"),
            *("-d", "{write_folder}", "-o", "{write_folder}Figures"),
        ),
        "once",
        "Todos los runs del trabajo, ordenados por E50",
    ),
    "lineage": Preset(
        "Linaje del run",
        "trace_lineage.py",
        ("{run}",),
        "run",
        "De qué runs viene por arranques en caliente",
    ),
    "custom": Preset(
        "Script propio",
        "",
        ("{run}",),
        "run",
        "Cualquier script de Python del repositorio",
    ),
}
