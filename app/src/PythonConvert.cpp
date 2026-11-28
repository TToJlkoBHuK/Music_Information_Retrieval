#include "PythonConvert.h"

#include <QCoreApplication>
#include <QVariantList>
#include <QVariantMap>

namespace mir::py {

QString qstring(pyb::handle value) {
    return QString::fromStdString(pyb::str(value).cast<std::string>());
}

pyb::str str(const QString& text) {
    const QByteArray utf8 = text.toUtf8();
    return pyb::str(utf8.constData(), static_cast<size_t>(utf8.size()));
}

QVariant toVariant(pyb::handle value) {
    if (value.is_none()) return {};
    // bool проверяется раньше int: в Python bool — подкласс int.
    if (pyb::isinstance<pyb::bool_>(value)) return value.cast<bool>();
    if (pyb::isinstance<pyb::int_>(value)) return QVariant::fromValue(value.cast<qlonglong>());
    if (pyb::isinstance<pyb::float_>(value)) return value.cast<double>();
    if (pyb::isinstance<pyb::str>(value)) return qstring(value);
    if (pyb::isinstance<pyb::dict>(value)) {
        QVariantMap map;
        for (const auto& item : value.cast<pyb::dict>()) {
            map.insert(qstring(item.first), toVariant(item.second));
        }
        return map;
    }
    if (pyb::isinstance<pyb::list>(value) || pyb::isinstance<pyb::tuple>(value)) {
        QVariantList list;
        for (const auto& item : value) list << toVariant(item);
        return list;
    }
    return qstring(value);  // Path и прочее — строкой
}

pyb::object fromVariant(const QVariant& value) {
    switch (value.metaType().id()) {
        case QMetaType::UnknownType:
            return pyb::none();
        case QMetaType::Bool:
            return pyb::bool_(value.toBool());
        case QMetaType::Int:
        case QMetaType::LongLong:
        case QMetaType::UInt:
        case QMetaType::ULongLong:
            return pyb::int_(value.toLongLong());
        case QMetaType::Double:
        case QMetaType::Float:
            return pyb::float_(value.toDouble());
        case QMetaType::QVariantMap: {
            pyb::dict dict;
            const QVariantMap map = value.toMap();
            for (auto it = map.cbegin(); it != map.cend(); ++it) {
                dict[str(it.key())] = fromVariant(it.value());
            }
            return dict;
        }
        case QMetaType::QVariantList:
        case QMetaType::QStringList: {
            pyb::list list;
            for (const QVariant& item : value.toList()) list.append(fromVariant(item));
            return list;
        }
        default:
            return str(value.toString());
    }
}

ErrorText describe(pyb::error_already_set& error) {
    ErrorText text;
    try {
        pyb::module_ errors = pyb::module_::import("mir.common.errors");
        const pyb::object value = error.value();
        text.cancelled = pyb::isinstance(value, errors.attr("CancelledError"));
        text.known = pyb::isinstance(value, errors.attr("MirError"));
        if (text.known) text.message = qstring(value.attr("user_message"));
        pyb::module_ traceback = pyb::module_::import("traceback");
        const pyb::object lines =
            traceback.attr("format_exception")(error.type(), value, error.trace());
        text.details = qstring(pyb::str("").attr("join")(lines)).trimmed();
    } catch (const std::exception& nested) {
        text.details = QString::fromUtf8(error.what()) + QStringLiteral("\n") +
                       QString::fromUtf8(nested.what());
    }
    if (text.details.isEmpty()) text.details = QString::fromUtf8(error.what());
    if (!text.known) {
        text.message = QCoreApplication::translate(
            "mir::py",
            "Internal error while processing. Details are in the log; please attach it "
            "when reporting the problem.");
    }
    return text;
}

}  // namespace mir::py
