#pragma once

// Перевод значений между Qt и Python. Вызывать только под GIL.
//
// Конвейер отдаёт итог словарём из строк, чисел и списков
// (PipelineResult.summary), поэтому окну не нужно знать типы mir: всё
// приходит как QVariantMap.

// У Qt `slots` — макрос, у Python — поле структуры PyType_Spec: без
// отмены макроса заголовки Python не компилируются после заголовков Qt.
#pragma push_macro("slots")
#undef slots
#include <pybind11/embed.h>
#pragma pop_macro("slots")

#include <QString>
#include <QVariant>

namespace mir::py {

namespace pyb = pybind11;

QVariant toVariant(pyb::handle value);
pyb::object fromVariant(const QVariant& value);
pyb::str str(const QString& text);
QString qstring(pyb::handle value);

// Текст ошибки Python для пользователя и для журнала.
struct ErrorText {
    QString message;   // user_message у MirError, иначе общее «внутренняя ошибка»
    QString details;   // класс, текст и traceback
    bool cancelled = false;
    bool known = false;  // MirError: ошибка предусмотрена конвейером
};

ErrorText describe(pyb::error_already_set& error);

}  // namespace mir::py
