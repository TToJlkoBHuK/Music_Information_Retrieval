#pragma once

// Настройки программы между запусками (QSettings).
//
// Здесь только то, что задаётся раз и надолго: язык, названия нот,
// соединение, MuseScore, кэш. Поправки к конкретной пьесе (темп,
// тональность, размер) живут в панели результата и не запоминаются: у
// следующего ролика они свои.

#include "Backend.h"

#include <QByteArray>
#include <QSettings>
#include <QString>
#include <QVariantMap>

namespace mir {

enum class NoteNames { Russian, English };

class AppSettings {
public:
    AppSettings();
    explicit AppSettings(const QString& iniFile);  // для тестов

    QString language() const;  // ru, en
    void setLanguage(const QString& language);

    NoteNames noteNames() const;  // до-ре-ми или C-D-E (#44 Б)
    void setNoteNames(NoteNames names);

    QString saveDir() const;
    void setSaveDir(const QString& dir);

    QString proxyMode() const;  // auto, none, manual
    void setProxyMode(const QString& mode);
    QString proxy() const;
    void setProxy(const QString& proxy);

    QString device() const;  // auto, cpu, cuda
    void setDevice(const QString& device);

    QString musescore() const;
    void setMusescore(const QString& path);

    QString cacheDir() const;
    void setCacheDir(const QString& dir);

    bool buildPdf() const;
    void setBuildPdf(bool build);

    double quantizeStrength() const;  // 0..1
    void setQuantizeStrength(double strength);

    // Журнал действий (ActionLog): по умолчанию ведётся.
    bool actionLog() const;
    void setActionLog(bool enabled);

    QByteArray windowGeometry() const;
    void setWindowGeometry(const QByteArray& geometry);

    // Технические поля настроек конвейера; музыкальные добавляет окно.
    PipelineOptions baseOptions() const;

    void sync() { settings_.sync(); }

    // Все сохранённые значения, кроме положения окна, — для журнала действий.
    QVariantMap snapshot() const;

private:
    QString text(const char* key, const QString& fallback = QString()) const;
    QSettings settings_;
};

}  // namespace mir
