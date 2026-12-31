"""Диалог настроек: всё, что можно поменять из командной строки, — здесь.

Правило простое и проверяется тестом (``tests/test_gui_settings.py``): каждый аргумент
``Settings.from_cli`` обязан иметь виджет в этом диалоге. Иначе получится знакомое
«в exe ведёт себя не так, как в консоли», и владелец снова будет искать причину на слух.

Диалог ничего не проверяет сам: он собирает значения и отдаёт их в
``Settings.from_cli(**values)``, поэтому все сообщения об ошибках и все замки пресетов
остаются в одном месте — в конфиге.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import (
    DEFAULT_PRESET,
    DROP_SHORT_MODES,
    KEY_FILTER_MODES,
    PLAY_SPEED_PROFILES,
    PRESET_DESCRIPTIONS,
    PRESET_MODES,
    QUANTIZE_MODES,
    QUANTIZE_PERCUSSION_MODES,
    SEPARATION_MODELS,
    SPLIT_BASIS_MODES,
)

#: Пункт «не трогать»: поле остаётся за пресетом и таблицей политик стемов. Если поле
#: не передать в ``Settings.from_cli`` совсем, флаг не заберёт его у политики стема —
#: иначе «по пресету» молча выключило бы, например, медленный бас.
UNSET_LABEL: str = "по пресету"

#: Профили скорости игры плюс ручное число и «как в пресете».
SPEED_CHOICES: tuple[str, ...] = (UNSET_LABEL, *PLAY_SPEED_PROFILES, "число")


def _combo(values: tuple[str, ...], current: str) -> QComboBox:
    """Выпадающий список с текущим значением, если оно там есть."""
    box = QComboBox()
    box.addItems(values)
    index = box.findText(current)
    box.setCurrentIndex(index if index >= 0 else 0)
    return box


class SettingsDialog(QDialog):
    """Все настройки распознавания в одном окне."""

    def __init__(self, values: dict[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Настройки распознавания")
        self.setMinimumWidth(560)
        current = dict(values or {})

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(10)

        hint = QLabel(
            "Пустое поле — значение по умолчанию. Рядом с каждым пунктом написано, "
            "что он делает с нотами."
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)

        # --- что считаем ---------------------------------------------------
        analysis = QGroupBox("Разделение и анализ")
        analysis_form = QFormLayout(analysis)

        self.preset_combo = _combo(PRESET_MODES, str(current.get("preset", DEFAULT_PRESET)))
        self.preset_combo.setToolTip(
            "\n".join(f"{name}: {text}" for name, text in PRESET_DESCRIPTIONS.items())
        )
        self.model_combo = _combo(SEPARATION_MODELS, str(current.get("model", "htdemucs_ft")))
        self.model_combo.setToolTip(
            "htdemucs — быстро; htdemucs_ft — точнее (по умолчанию); "
            "htdemucs_6s — отделяет гитару и пианино"
        )
        self.device_combo = _combo(("auto", "cpu", "cuda"), str(current.get("device", "auto")))
        self.device_combo.setToolTip("auto — CUDA, если есть, иначе процессор")
        self.jobs_spin = QSpinBox()
        self.jobs_spin.setRange(1, 8)
        self.jobs_spin.setValue(int(current.get("jobs", 1)))
        self.jobs_spin.setToolTip("Сколько дорожек разделять параллельно")
        self.segment_edit = QLineEdit(str(current.get("segment", "") or ""))
        self.segment_edit.setPlaceholderText("пусто = авто")
        self.segment_edit.setToolTip("Длина окна разделения в секундах; больше = точнее и медленнее")
        self.force_check = QCheckBox("Пересчитать стемы заново")
        self.force_check.setChecked(bool(current.get("force", False)))
        self.candidates_check = QCheckBox("Кандидатный файл (варианты нот рядом)")
        self.candidates_check.setChecked(bool(current.get("candidates", False)))

        analysis_form.addRow("Пресет", self.preset_combo)
        analysis_form.addRow("Модель", self.model_combo)
        analysis_form.addRow("Устройство", self.device_combo)
        analysis_form.addRow("Потоков", self.jobs_spin)
        analysis_form.addRow("Сегмент, с", self.segment_edit)
        analysis_form.addRow("", self.force_check)
        analysis_form.addRow("", self.candidates_check)
        outer.addWidget(analysis)

        # --- чистка нот ----------------------------------------------------
        cleanup = QGroupBox("Чистка нот")
        cleanup_form = QFormLayout(cleanup)

        self.speed_combo = _combo(SPEED_CHOICES, str(current.get("play_speed", UNSET_LABEL)))
        self.speed_combo.setToolTip(
            "Во сколько раз исполнитель медленнее «ровной» игры: short/normal/fast "
            "или своё число 0.5–2.5"
        )
        self.speed_value = QDoubleSpinBox()
        self.speed_value.setRange(0.5, 2.5)
        self.speed_value.setSingleStep(0.05)
        self.speed_value.setValue(float(current.get("play_speed_k", 1.0)))
        self.speed_value.setEnabled(self.speed_combo.currentText() == "число")
        self.speed_combo.currentTextChanged.connect(
            lambda text: self.speed_value.setEnabled(text == "число")
        )
        self.quantize_combo = _combo(QUANTIZE_MODES, str(current.get("quantize", "1/16")))
        self.quantize_combo.setToolTip("Притягивать ноты к сетке: off, 1/16 или 1/8")
        self.percussion_combo = _combo(
            QUANTIZE_PERCUSSION_MODES, str(current.get("quantize_percussion", "kick_snare"))
        )
        self.percussion_combo.setToolTip(
            "Бочка и снейр — к сетке; хэты и тарелки не трогаем, иначе теряется грув"
        )
        self.key_filter_combo = _combo(
            (UNSET_LABEL, *KEY_FILTER_MODES), str(current.get("key_filter", UNSET_LABEL))
        )
        self.key_filter_combo.setToolTip(
            "Убирать ноты вне лада: safe — только явные промахи, smart — по уверенности, "
            "strict — жёстко"
        )
        self.key_from_stems_check = QCheckBox("Определять лад по стемам")
        self.key_from_stems_check.setChecked(bool(current.get("key_from_stems", False)))
        self.key_override_edit = QLineEdit(str(current.get("key_override", "") or ""))
        self.key_override_edit.setPlaceholderText("пусто = авто, иначе Dm, F# major")
        self.drop_short_combo = _combo(
            (UNSET_LABEL, *DROP_SHORT_MODES), str(current.get("drop_short", UNSET_LABEL))
        )
        self.drop_short_combo.setToolTip(
            "Выкидывать слишком короткие ноты: safe — только мусор, strict — жёстко"
        )
        self.split_basis_combo = _combo(
            (UNSET_LABEL, *SPLIT_BASIS_MODES), str(current.get("split_basis", UNSET_LABEL))
        )
        self.split_basis_combo.setToolTip(
            "Делить стем на партии: weights — по семи признакам, median — по длине"
        )
        self.policies_edit = QLineEdit(str(current.get("stem_policies", "") or ""))
        self.policies_edit.setPlaceholderText(
            "пусто = таблица пресета; иначе bass:slow,other:strict"
        )
        self.policies_edit.setToolTip("Переопределить политику стема вручную")
        self.split_duration_edit = QLineEdit(str(current.get("split_duration", "") or ""))
        self.split_duration_edit.setPlaceholderText("пусто = не используется, иначе миллисекунды")
        self.split_duration_edit.setToolTip(
            "Старый способ деления: порог по длине ноты в миллисекундах"
        )

        cleanup_form.addRow("Скорость игры", self.speed_combo)
        cleanup_form.addRow("Множитель", self.speed_value)
        cleanup_form.addRow("Квантование", self.quantize_combo)
        cleanup_form.addRow("Ударные", self.percussion_combo)
        cleanup_form.addRow("Фильтр лада", self.key_filter_combo)
        cleanup_form.addRow("", self.key_from_stems_check)
        cleanup_form.addRow("Свой лад", self.key_override_edit)
        cleanup_form.addRow("Короткие ноты", self.drop_short_combo)
        cleanup_form.addRow("Деление стема", self.split_basis_combo)
        cleanup_form.addRow("Порог деления, мс", self.split_duration_edit)
        cleanup_form.addRow("Политики", self.policies_edit)
        outer.addWidget(cleanup)

        # --- вибрато -------------------------------------------------------
        vibrato = QGroupBox("Вибрато")
        vibrato_form = QFormLayout(vibrato)
        # Три состояния: у гитары в пресете вибрато включено, и «выключить» здесь —
        # это уже решение владельца, а не молчаливое значение по умолчанию.
        self.vibrato_combo = _combo(
            (UNSET_LABEL, "включить", "выключить"),
            str(current.get("vibrato_filter", UNSET_LABEL)),
        )
        self.vibrato_ratio = QDoubleSpinBox()
        self.vibrato_ratio.setRange(1.0, 3.0)
        self.vibrato_ratio.setSingleStep(0.1)
        self.vibrato_ratio.setValue(float(current.get("vibrato_ratio", 2.0)))
        self.vibrato_ratio.setToolTip("Во сколько раз нота с вибрато длиннее одной её волны")
        self.vibrato_overlap = QDoubleSpinBox()
        self.vibrato_overlap.setRange(0.0, 1.0)
        self.vibrato_overlap.setSingleStep(0.05)
        self.vibrato_overlap.setValue(float(current.get("vibrato_overlap", 0.5)))
        self.vibrato_overlap.setToolTip("Какая доля соседних нот должна перекрываться")
        self.vibrato_max_short = QSpinBox()
        self.vibrato_max_short.setRange(50, 600)
        self.vibrato_max_short.setSingleStep(10)
        self.vibrato_max_short.setValue(int(current.get("vibrato_max_short_ms", 300)))
        self.vibrato_max_short.setToolTip("Самая длинная нота, которую считаем волной вибрато")

        vibrato_form.addRow("Вибрато", self.vibrato_combo)
        vibrato_form.addRow("Отношение", self.vibrato_ratio)
        vibrato_form.addRow("Перекрытие", self.vibrato_overlap)
        vibrato_form.addRow("Волна до, мс", self.vibrato_max_short)
        outer.addWidget(vibrato)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Применить")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    # --- значения -------------------------------------------------------

    def values(self) -> dict[str, Any]:
        """Аргументы ``Settings.from_cli``.

        Пункт «по пресету» в словарь не попадает: оставленное на пресет поле не должно
        приезжать в настройки явным значением — иначе флаг забирает поле у таблицы
        политик стемов и, например, бас перестаёт играть «медленно».
        """
        values: dict[str, Any] = {
            "preset": self.preset_combo.currentText(),
            "model": self.model_combo.currentText(),
            "device": self.device_combo.currentText(),
            "jobs": self.jobs_spin.value(),
            "force": self.force_check.isChecked(),
            "candidates": self.candidates_check.isChecked(),
            "quantize": self.quantize_combo.currentText(),
            "quantize_percussion": self.percussion_combo.currentText(),
            "key_from_stems": self.key_from_stems_check.isChecked(),
            "vibrato_ratio": self.vibrato_ratio.value(),
            "vibrato_overlap": self.vibrato_overlap.value(),
            "vibrato_max_short_ms": float(self.vibrato_max_short.value()),
        }
        speed = self.speed_combo.currentText()
        if speed == "число":
            values["play_speed"] = self.speed_value.value()
        elif speed != UNSET_LABEL:
            values["play_speed"] = speed
        for name, widget in (
            ("key_filter", self.key_filter_combo),
            ("drop_short", self.drop_short_combo),
            ("split_basis", self.split_basis_combo),
        ):
            chosen = widget.currentText()
            if chosen != UNSET_LABEL:
                values[name] = chosen
        vibrato = self.vibrato_combo.currentText()
        if vibrato == "включить":
            values["vibrato_filter"] = "on"
        elif vibrato == "выключить":
            values["vibrato_filter"] = "off"
        segment = self.segment_edit.text().strip()
        if segment:
            values["segment"] = int(segment)
        split_duration = self.split_duration_edit.text().strip()
        if split_duration:
            values["split_duration"] = split_duration
        key_override = self.key_override_edit.text().strip()
        if key_override:
            values["key_override"] = key_override
        policies = self.policies_edit.text().strip()
        if policies:
            values["stem_policies"] = policies
        return values

    def summary(self) -> str:
        """Строка для панели: что сейчас включено, без открытия диалога."""
        values = self.values()
        parts = [
            f'пресет {values["preset"]}',
            f'модель {values["model"]}',
            f'лад {values.get("key_filter", UNSET_LABEL)}',
            f'квант {values["quantize"]}',
            f'деление {values.get("split_basis", UNSET_LABEL)}',
        ]
        if values.get("vibrato_filter"):
            parts.append("вибрато " + values["vibrato_filter"])
        return " · ".join(parts)
