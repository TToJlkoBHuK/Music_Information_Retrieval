#include "AppSettings.h"

#include <QStandardPaths>

namespace mir {

namespace {

const QStringList kProxyModes = {QStringLiteral("auto"), QStringLiteral("none"),
                                 QStringLiteral("manual")};
const QStringList kDevices = {QStringLiteral("auto"), QStringLiteral("cpu"),
                              QStringLiteral("cuda")};

QString oneOf(const QString& value, const QStringList& allowed) {
    return allowed.contains(value) ? value : allowed.first();
}

}  // namespace

AppSettings::AppSettings() : settings_() {}

AppSettings::AppSettings(const QString& iniFile) : settings_(iniFile, QSettings::IniFormat) {}

QString AppSettings::text(const char* key, const QString& fallback) const {
    return settings_.value(QString::fromLatin1(key), fallback).toString();
}

QString AppSettings::language() const {
    return oneOf(text("ui/language", QStringLiteral("ru")),
                 {QStringLiteral("ru"), QStringLiteral("en")});
}

void AppSettings::setLanguage(const QString& language) {
    settings_.setValue(QStringLiteral("ui/language"), language);
}

NoteNames AppSettings::noteNames() const {
    return text("ui/note_names", QStringLiteral("ru")) == QStringLiteral("en") ? NoteNames::English
                                                                              : NoteNames::Russian;
}

void AppSettings::setNoteNames(NoteNames names) {
    settings_.setValue(QStringLiteral("ui/note_names"),
                       names == NoteNames::English ? QStringLiteral("en") : QStringLiteral("ru"));
}

QString AppSettings::saveDir() const {
    return text("output/save_dir",
                QStandardPaths::writableLocation(QStandardPaths::DocumentsLocation));
}

void AppSettings::setSaveDir(const QString& dir) {
    settings_.setValue(QStringLiteral("output/save_dir"), dir);
}

QString AppSettings::proxyMode() const {
    return oneOf(text("network/proxy_mode", QStringLiteral("auto")), kProxyModes);
}

void AppSettings::setProxyMode(const QString& mode) {
    settings_.setValue(QStringLiteral("network/proxy_mode"), oneOf(mode, kProxyModes));
}

QString AppSettings::proxy() const { return text("network/proxy"); }

void AppSettings::setProxy(const QString& proxy) {
    settings_.setValue(QStringLiteral("network/proxy"), proxy.trimmed());
}

QString AppSettings::device() const {
    return oneOf(text("processing/device", QStringLiteral("auto")), kDevices);
}

void AppSettings::setDevice(const QString& device) {
    settings_.setValue(QStringLiteral("processing/device"), oneOf(device, kDevices));
}

QString AppSettings::musescore() const { return text("output/musescore"); }

void AppSettings::setMusescore(const QString& path) {
    settings_.setValue(QStringLiteral("output/musescore"), path.trimmed());
}

QString AppSettings::cacheDir() const { return text("processing/cache_dir"); }

void AppSettings::setCacheDir(const QString& dir) {
    settings_.setValue(QStringLiteral("processing/cache_dir"), dir.trimmed());
}

bool AppSettings::buildPdf() const {
    return settings_.value(QStringLiteral("output/pdf"), true).toBool();
}

void AppSettings::setBuildPdf(bool build) {
    settings_.setValue(QStringLiteral("output/pdf"), build);
}

double AppSettings::quantizeStrength() const {
    const double value = settings_.value(QStringLiteral("notation/quantize"), 0.7).toDouble();
    return qBound(0.0, value, 1.0);
}

void AppSettings::setQuantizeStrength(double strength) {
    settings_.setValue(QStringLiteral("notation/quantize"), qBound(0.0, strength, 1.0));
}

bool AppSettings::actionLog() const {
    return settings_.value(QStringLiteral("ui/action_log"), true).toBool();
}

void AppSettings::setActionLog(bool enabled) {
    settings_.setValue(QStringLiteral("ui/action_log"), enabled);
}

QVariantMap AppSettings::snapshot() const {
    QVariantMap values;
    for (const QString& key : settings_.allKeys()) {
        if (key != QStringLiteral("ui/geometry")) values.insert(key, settings_.value(key));
    }
    return values;
}

QByteArray AppSettings::windowGeometry() const {
    return settings_.value(QStringLiteral("ui/geometry")).toByteArray();
}

void AppSettings::setWindowGeometry(const QByteArray& geometry) {
    settings_.setValue(QStringLiteral("ui/geometry"), geometry);
}

PipelineOptions AppSettings::baseOptions() const {
    PipelineOptions options;
    options.proxyMode = proxyMode();
    if (options.proxyMode == QStringLiteral("manual")) options.proxy = proxy();
    options.device = device();
    options.musescore = musescore();
    options.cacheDir = cacheDir();
    options.pdf = buildPdf();
    options.quantizeStrength = quantizeStrength();
    return options;
}

}  // namespace mir
