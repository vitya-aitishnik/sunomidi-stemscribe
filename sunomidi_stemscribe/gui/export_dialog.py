"""Диалог сохранения: вариант набора файлов и две галочки.

Тонкая обёртка над :class:`~sunomidi_stemscribe.gui.export.ExportOptions`:
радиокнопки выбирают вариант (только финальный / финальный + первоначальный /
все MIDI и стемы), галочки — описания и MIDI по дорожкам.  Вся логика записи
живёт в :mod:`sunomidi_stemscribe.gui.export`.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from .export import (
    VARIANT_ALL,
    VARIANT_FINAL,
    VARIANT_FINAL_INITIAL,
    ExportOptions,
)


class ExportDialog(QDialog):
    """Что именно сохранять из окна."""

    def __init__(self, parent: QWidget | None = None, options: ExportOptions | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Сохранить MIDI")
        self.setMinimumWidth(440)
        current = options or ExportOptions()

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Что сохранить:"))

        self.variant_group = QButtonGroup(self)
        self.final_radio = QRadioButton("Только финальный MIDI (отредактированный)")
        self.final_initial_radio = QRadioButton("Финальный + первоначальный MIDI")
        self.all_radio = QRadioButton("Все MIDI + стемы (пер-стем .mid, stems/*.wav, финальный)")
        for radio, variant in (
            (self.final_radio, VARIANT_FINAL),
            (self.final_initial_radio, VARIANT_FINAL_INITIAL),
            (self.all_radio, VARIANT_ALL),
        ):
            radio.setProperty("variant", variant)
            radio.setChecked(current.variant == variant)
            self.variant_group.addButton(radio)
            layout.addWidget(radio)

        layout.addSpacing(8)
        self.descriptions_check = QCheckBox(
            "Экспортировать описания (meta.json, humanize.json, *.notes.json, refine.json)"
        )
        self.descriptions_check.setChecked(current.descriptions)
        layout.addWidget(self.descriptions_check)

        self.per_track_check = QCheckBox("Экспортировать MIDI по дорожкам (<stem>.mid)")
        self.per_track_check.setToolTip(
            "Отдельные файлы по дорожкам собираются из текущей правки; "
            "отсутствующие исходники пропускаются с записью в лог"
        )
        self.per_track_check.setChecked(current.per_track_midi)
        layout.addWidget(self.per_track_check)

        layout.addSpacing(8)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def options(self) -> ExportOptions:
        """Выбранные параметры экспорта."""
        variant = VARIANT_FINAL
        for radio in (self.final_radio, self.final_initial_radio, self.all_radio):
            if radio.isChecked():
                variant = str(radio.property("variant"))
                break
        return ExportOptions(
            variant=variant,
            descriptions=self.descriptions_check.isChecked(),
            per_track_midi=self.per_track_check.isChecked(),
        )
