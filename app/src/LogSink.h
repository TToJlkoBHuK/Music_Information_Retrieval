#pragma once

// Журнал Python → окно (NF-19).
//
// Питоновский обработчик журнала вызывается в том потоке, где пишется
// сообщение, — обычно в рабочем. Сигнал отсюда Qt доставит окну очередью,
// в его потоке.

#include <QObject>
#include <QString>

namespace mir {

class LogSink : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;

    void post(const QString& text) { emit line(text); }

signals:
    void line(const QString& text);
};

}  // namespace mir
