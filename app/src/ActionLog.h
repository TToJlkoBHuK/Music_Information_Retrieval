#pragma once

// Журнал действий пользователя — для тестирования и поиска ошибок.
//
// Пишет в текстовый файл всё, что человек делает в окнах программы:
// нажатия кнопок, выбор в списках, итог ввода в поля, переключение
// вкладок, открытие и закрытие окон, перетаскивание, горячие клавиши,
// щелчки мимо кнопок, сворачивание и уход в другую программу. Рядом —
// отметки из кода: ход обработки, итог, выбранные файлы, плашки.
//
// Подключается одним фильтром событий на всё приложение, поэтому виджеты
// о журнале не знают: новая кнопка попадает в журнал сама.
//
// Что не пишется: набор текста по буквам (только итог поля), содержимое
// полей со скрытым вводом, пароль в адресе прокси. Домашняя папка
// пользователя заменяется на «~». Файл остаётся на этом компьютере.

#include <QElapsedTimer>
#include <QFile>
#include <QMutex>
#include <QObject>
#include <QString>
#include <QVariantMap>

#include <functional>

class QAbstractButton;
class QWidget;

namespace mir {

class ActionLog : public QObject {
    Q_OBJECT
public:
    explicit ActionLog(QObject* parent = nullptr);
    ~ActionLog() override;

    // Начать новый файл actions-ГГГГММДД-ЧЧММСС.log в папке. Файлы старше
    // keepDays и сверх keepFiles последних удаляются. Если прошлый запуск
    // не дошёл до выхода, это отмечается в начале нового файла.
    bool open(const QString& directory, int keepDays = 30, int keepFiles = 50);
    QString path() const;

    // Папка журналов программы (там же журнал Python).
    static QString folder();

    // Следить за всеми окнами приложения.
    void install();

    // Откуда брать настройки: их изменения записываются при закрытии окон.
    void setSettingsSource(std::function<QVariantMap()> source);

    // Отметка из кода. Без открытого журнала ничего не делает.
    static void note(const QString& kind, const QString& text);

    // Приостановить или продолжить запись (галочка в настройках).
    static void setEnabled(bool enabled);

    // Последний запуск, отмеченный при открытии как незавершённый.
    QString previousUnfinished() const { return previousUnfinished_; }

    // «QPushButton «Сохранить PDF…» — MainWindow › Файлы».
    static QString describe(const QWidget* widget);

    // Пароль в адресе — звёздочками, домашняя папка — «~», пробелы и
    // переводы строк — одним пробелом, длина — не больше limit.
    static QString clean(const QString& text, int limit = 300);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void write(const QString& kind, const QString& target, const QString& details = QString());
    void hook(QWidget* widget);
    void logButton(QAbstractButton* button, bool checked);
    void checkSettings();
    bool seen(QEvent* event);
    void markTouched(QObject* target);

    static ActionLog* active_;
    QFile file_;
    QMutex mutex_;
    QElapsedTimer clock_;
    bool enabled_ = true;
    QString previousUnfinished_;
    std::function<QVariantMap()> settingsSource_;
    QVariantMap settings_;
    const void* lastEvent_ = nullptr;
    int lastType_ = 0;
    quint64 lastStamp_ = 0;
    quint64 lastSignature_ = 0;
    int lastAppState_ = -1;
    qint64 lastZoom_ = -1000;
    const void* lastAction_ = nullptr;
    qint64 lastActionTime_ = -1000;
};

}  // namespace mir
