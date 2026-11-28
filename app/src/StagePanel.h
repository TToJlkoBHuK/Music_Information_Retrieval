#pragma once

// Прогресс по этапам (F-30): загрузка → анализ видео → анализ звука →
// сборка нот. Одна полоска на всё не объясняла бы, почему ждать минуты;
// по строке на этап видно, что именно сейчас происходит.

#include "Backend.h"

#include <QElapsedTimer>
#include <QTimer>
#include <QWidget>

class QLabel;
class QProgressBar;

namespace mir {

class StagePanel : public QWidget {
    Q_OBJECT
public:
    enum Step { Download, Video, Audio, Score, StepCount };
    enum class State { Waiting, Running, Done, Skipped, Failed };

    explicit StagePanel(QWidget* parent = nullptr);

    // Новый разбор: все строки ждут. rebuildOnly — только «Сборка нот».
    void reset(bool rebuildOnly);
    void update(Stage stage, double fraction);
    // Конец: незапущенные этапы — «пропущен», текущий — «готово» или «ошибка».
    void finish(bool ok);

    State state(Step step) const { return states_[step]; }
    int percent(Step step) const;
    QString elapsedText() const;

    static Step stepOf(Stage stage);
    // Доля этапа конвейера внутри строки: строка «Сборка нот» — это сверка
    // каналов, нотный текст и экспорт файлов подряд.
    static double rowFraction(Stage stage, double fraction);

private:
    void setState(Step step, State state);
    void tick();

    QLabel* icons_[StepCount] = {};
    QLabel* titles_[StepCount] = {};
    QProgressBar* bars_[StepCount] = {};
    QLabel* times_[StepCount] = {};
    State states_[StepCount] = {};
    bool used_[StepCount] = {};
    QElapsedTimer stepTimers_[StepCount];
    qint64 stepMs_[StepCount] = {};
    QLabel* total_ = nullptr;
    QElapsedTimer clock_;
    QTimer ticker_;
    int current_ = -1;
};

}  // namespace mir
