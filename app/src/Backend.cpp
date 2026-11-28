#include "Backend.h"

namespace mir {

Stage stageFromString(const QString& name) {
    static const QHash<QString, Stage> stages = {
        {QStringLiteral("download"), Stage::Download}, {QStringLiteral("demux"), Stage::Demux},
        {QStringLiteral("vision"), Stage::Vision},     {QStringLiteral("audio"), Stage::Audio},
        {QStringLiteral("fusion"), Stage::Fusion},     {QStringLiteral("notation"), Stage::Notation},
        {QStringLiteral("export"), Stage::Export},
    };
    return stages.value(name, Stage::Unknown);
}

QVariantMap PipelineOptions::toMap() const {
    QVariantMap map;
    if (bpm > 0) map.insert(QStringLiteral("bpm"), bpm);
    if (!key.isEmpty()) map.insert(QStringLiteral("key"), key);
    if (!meter.isEmpty()) map.insert(QStringLiteral("meter"), meter);
    if (quantizeStrength >= 0) map.insert(QStringLiteral("quantize_strength"), quantizeStrength);
    if (!proxyMode.isEmpty()) map.insert(QStringLiteral("proxy_mode"), proxyMode);
    if (!proxy.isEmpty()) map.insert(QStringLiteral("proxy"), proxy);
    if (!device.isEmpty()) map.insert(QStringLiteral("device"), device);
    if (!cacheDir.isEmpty()) map.insert(QStringLiteral("cache_dir"), cacheDir);
    if (!musescore.isEmpty()) map.insert(QStringLiteral("musescore"), musescore);
    if (!title.isEmpty()) map.insert(QStringLiteral("title"), title);
    map.insert(QStringLiteral("pdf"), pdf);
    return map;
}

QString PipelineOutcome::file(const QString& kind) const {
    return summary.value(QStringLiteral("files")).toMap().value(kind).toString();
}

QStringList PipelineOutcome::warnings() const {
    QStringList result;
    const QVariantList list = summary.value(QStringLiteral("warnings")).toList();
    for (const QVariant& item : list) result << item.toString();
    return result;
}

}  // namespace mir
