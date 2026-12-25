"""Window 1, configuration: every tab except the architecture."""

from textual import on
from textual.containers import Horizontal
from textual.widgets import Button, Label, Static

from . import schedule as periods
from .fields import CODES, RATES, Entry, FieldRow, NewOption, dict_rows
from .navigation import Form, PushButton
from .sweeps import SWEEP_SUFFIX, toggle_sweep

MODEL_FORMULAS = {
    "J1J2Square": "H = J1 Σ_NN σ·σ + J2 Σ_NNN σ·σ + Σ_i h·σ_i",
    "SSMSquare": "H = J Σ_NN σ·σ + Jp Σ_dímeros σ·σ + Σ_i h·σ_i",
    "IsingSquare": "H = h Σ_i σ^op_i + J Σ_NN σᶻσᶻ",
    "LRSquare": "H = Σ_i h·σ_i + Σ_{i<j} (J/𝒩) r_ij^{−α} σᶻσᶻ",
    "LRChain": "H = Σ_i h·σ_i + Σ_{i<j} (J/𝒩) r_ij^{−α} σᶻσᶻ;  tamaños [[L, 1]]",
    "Oxalate": "J-K-Γ triangular: J = a sinθ cosφ, K = a sinθ sinφ, Γ = a cosθ",
}
NEW_PARAMETER = {"fields": [0.0, 0.0, 0.0], "ops": [["X", "Z"], ["ZZ"]]}


class ConfigPane(Form):
    """A tab that is drawn again from the experiment when its structure changes."""

    @property
    def experiment(self):
        return self.app.experiment

    @property
    def catalog(self):
        return self.app.catalog

    def rebuild(self):
        self.refresh(recompose=True)

    @on(NewOption.Added)
    def changed(self):
        """The structure changed: draw it and update what depends on it."""
        self.rebuild()
        self.app.update_summary()


class HamiltonianPane(ConfigPane):
    def compose(self):
        cm, model = self.experiment.cm, self.experiment.cm["CM"]
        selection = model["selection"]
        yield Label("Modelo", classes="section")
        yield FieldRow(
            Entry(
                model,
                "selection",
                label="modelo",
                choices=tuple(self.catalog.models),
                topic="CM.selection",
            )
        )
        yield Static(MODEL_FORMULAS.get(selection, ""), id="formula", markup=False)
        yield Label("Parámetros", classes="section")
        for key in model[selection]:
            yield from self._parameter(model[selection], key)
        yield FieldRow(
            Entry(
                cm,
                "mode",
                label="combinar barridos",
                choices=("for", "zip"),
                help="for: todas las combinaciones; zip: elemento a elemento",
                topic="sweep.mode",
            )
        )
        yield Label("Red", classes="section")
        yield FieldRow(Entry(cm, "sizes", "tamaños", "[[L0, L1], ...]"))
        lattice = cm["kwargs_lattice"]
        yield FieldRow(
            Entry(
                lattice,
                "bc",
                "contorno",
                choices=("periodic", "open"),
                default="open",
                topic="lattice.bc",
            )
        )
        yield FieldRow(
            Entry(
                lattice,
                "order",
                "orden de los sitios",
                choices=("default_1", "default_2", "snake_1", "snake_2"),
                help="default_2 con redes equivariantes",
                topic="lattice.order",
            )
        )
        yield Label("Espacio de Hilbert y unidades", classes="section")
        yield FieldRow(
            Entry(
                self.experiment.sim,
                "sz_total",
                help="0: sector Sz = 0; null: sin fijar",
            )
        )
        yield FieldRow(
            Entry(cm, "S_operators", help="no: matrices de Pauli σ; sí: S = σ/2")
        )

    def _parameter(self, block, key):
        is_sweep = key.endswith(SWEEP_SUFFIX)
        name = key.removesuffix(SWEEP_SUFFIX)
        help_text = "lista de valores: un punto por cada uno" if is_sweep else ""
        with Horizontal(classes="with-button"):
            yield FieldRow(Entry(block, key, label=name, help=help_text, topic=name))
            button = PushButton(
                "Fijar" if is_sweep else "Barrer", classes="sweep small"
            )
            button.parameter = key
            yield button

    @on(FieldRow.Changed)
    def _model_changed(self, event):
        model = self.experiment.cm["CM"]
        if event.entry.container is not model:
            return
        name = model["selection"]
        if name not in model:
            model[name] = {
                parameter: NEW_PARAMETER.get(parameter, 1.0)
                for parameter in self.catalog.models[name]
            }
        self.rebuild()

    @on(Button.Pressed, ".sweep")
    def _toggle_sweep(self, event):
        model = self.experiment.cm["CM"]
        toggle_sweep(model[model["selection"]], event.button.parameter)
        self.changed()


class SamplerPane(ConfigPane):
    def compose(self):
        sim, sampler = self.experiment.sim, self.experiment.sim["sampler"]
        yield Label("Muestreo", classes="section")
        yield FieldRow(
            Entry(
                sampler,
                "selection",
                "muestreador",
                "nkARSampler: redes autorregresivas",
                choices=("metropolis", "nkARSampler"),
                topic="sampler.selection",
            )
        )
        # An entry of the selected block replaces the general one of the same name
        block = sampler.setdefault(sampler["selection"], {})
        for key, help_text in (
            ("n_chains_per_rank", "cadenas por GPU"),
            ("n_samples_per_chain", "muestras por cadena y paso"),
            ("chunk_sampler", "cadenas por pasada al muestrear; null: todas"),
            ("chunk_vstate", "muestras por trozo; divide las muestras por GPU"),
        ):
            owner = block if key in block else sampler
            yield FieldRow(Entry(owner, key, help=help_text))
        if sampler["selection"] == "metropolis":
            rules = block.setdefault("sampler", {})
            yield Label("Metropolis", classes="section")
            names = ", ".join(self.catalog.rules)
            yield FieldRow(Entry(rules, "rules", "reglas", names))
            yield FieldRow(Entry(rules, "prules", "probabilidades", "una por regla"))
            yield FieldRow(
                Entry(
                    rules,
                    "initial_state",
                    "estado inicial",
                    choices=("hilbert", "M0", "Mmax"),
                )
            )
        yield Label("Semilla y precisión", classes="section")
        yield FieldRow(
            Entry(sim, "seed", "semilla", "sin ella: la hora", is_optional=True)
        )
        yield FieldRow(
            Entry(
                sim,
                "network_dtype",
                "precisión de la red",
                choices=tuple(self.catalog.dtypes),
                default="float64",
                is_optional=True,
            )
        )
        yield FieldRow(
            Entry(
                sim,
                "matmul_precision",
                "productos de matrices",
                "highest con float32",
                choices=tuple(self.catalog.matmul_precisions),
                default="highest",
                is_optional=True,
            )
        )

    @on(FieldRow.Changed)
    def _sampler_changed(self, event):
        if event.entry.key == "selection":
            self.rebuild()


DRIVER_OPTIONS = {
    "vmc_sr_netket": "momentum, on_the_fly, use_ntk, proj_reg, jacobian_dtype",
    "vmc_netket": "SR, solver",
}


class TrainingPane(ConfigPane):
    def compose(self):
        sim = self.experiment.sim
        plan = sim["schedule"]
        yield Label("Schedule: periodos de cada etapa de la red", classes="section")
        yield Static(
            "lr: número, lin(y0,y1), exp(y0,y1) o sig(y0,y1,época). "
            "Módulos: A (todos) o códigos separados por comas.",
            classes="note",
            markup=False,
        )
        for stage in range(periods.n_stages(plan)):
            yield from self._stage(plan, stage)
        yield FieldRow(
            Entry(
                plan,
                "diag_shift",
                help="una curva, p. ej. sig(0.01,0.0001,400), o una lista por etapa",
            )
        )
        yield FieldRow(
            Entry(plan["learning_rate"], "rescale", help="multiplica todos los lr")
        )
        vmc = sim["VMC"]
        yield Label("Driver", classes="section")
        yield FieldRow(
            Entry(
                vmc,
                "selection",
                "driver",
                choices=tuple(self.catalog.drivers),
                topic="VMC.selection",
            )
        )
        driver = vmc.setdefault(vmc["selection"], {})
        yield from dict_rows(driver, vmc["selection"], {"mode": ("complex", "real")})
        yield NewOption(driver, DRIVER_OPTIONS.get(vmc["selection"], ""))
        yield Label("Optimizador", classes="section")
        yield from dict_rows(
            sim["optimizer"], "optimizer", {"optimizer": ("sgd", "adam")}
        )

    def _stage(self, plan, stage):
        yield Label(f"stage{stage}", classes="subsection period-stage")
        rates = plan["learning_rate"]
        for number, (era, period) in enumerate(periods.periods(plan, stage), start=1):
            with Horizontal(classes="period"):
                for key, label, codec in (
                    ("epochs_struct", f"{number}. épocas", None),
                    ("modes_struct", "módulos", CODES),
                    ("lr_struct", "lr", RATES),
                ):
                    options = {"codec": codec} if codec else {}
                    items = rates[key][stage][era]
                    yield FieldRow(Entry(items, period, label, topic=key, **options))
                button = PushButton("✕", classes="remove-period small")
                button.place = (stage, era, period)
                yield button
        button = PushButton("+ periodo", classes="add-period small")
        button.place = (stage,)
        yield button

    @on(FieldRow.Changed)
    def _driver_changed(self, event):
        if event.entry.container is self.experiment.sim["VMC"]:
            self.rebuild()

    @on(Button.Pressed, ".add-period")
    def _add(self, event):
        periods.add_period(self.experiment.sim["schedule"], *event.button.place)
        self.changed()

    @on(Button.Pressed, ".remove-period")
    def _remove(self, event):
        periods.remove_period(self.experiment.sim["schedule"], *event.button.place)
        self.changed()


CALLBACKS = {
    "keeper": "guarda los mejores estados; obligatorio",
    "checkpoint": "guarda el estado cada do_each épocas",
    "energy_plot": "gráfica de la energía en vivo",
    "modphase": "módulo y fase durante el entrenamiento",
    "sanity": "diagnóstico de gradientes, muestreo y función de onda",
    "leaves_gradient": "estadística del gradiente por hoja",
}


class CallbacksPane(ConfigPane):
    def compose(self):
        callback = self.experiment.sim["callback"]
        modes = ", ".join(self.catalog.keeper_modes)
        for name, help_text in CALLBACKS.items():
            yield Label(name, classes=f"section callback-{name}")
            yield FieldRow(
                Entry(
                    callback,
                    name,
                    "activo",
                    help_text,
                    default=False,
                    is_bool=True,
                    topic=f"callback.{name}",
                )
            )
            if callback.get(name):
                if name == "keeper":
                    yield Static(f"mode: {modes}", classes="note", markup=False)
                setup = callback.setdefault(f"{name}_setup", {})
                yield from dict_rows(setup, name)
                yield NewOption(setup, "docs/03_configuracion.md, §3.1.1")

    @on(FieldRow.Changed)
    def _switched(self, event):
        if event.entry.key in CALLBACKS:
            self.rebuild()


class WarmStartPane(ConfigPane):
    def compose(self):
        load = self.experiment.hydra["load_model"]
        yield Label("Arranque en caliente", classes="section")
        yield Static(
            "Parte del estado de otro run ya terminado. En stage0, `load` "
            "(pestaña Arquitectura) dice qué módulos se cargan.",
            classes="note",
            markup=False,
        )
        yield FieldRow(
            Entry(
                load, "parameters", "cargar parámetros", topic="load_model.parameters"
            )
        )
        yield FieldRow(
            Entry(load, "sampler", "cargar cadenas", topic="load_model.sampler")
        )
        yield FieldRow(
            Entry(
                load,
                "checkpoint",
                help="época, solo con *_checkpoint.orbax/",
                topic="load_model.checkpoint",
            )
        )
        yield FieldRow(
            Entry(
                load,
                "load_from",
                "orígenes",
                '["ruta"], en la máquina del run: JSON de resultados, carpeta, orbax',
            )
        )
