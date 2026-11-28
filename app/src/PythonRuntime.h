#pragma once

// Встроенный интерпретатор Python (pybind11 embed).
//
// Тот же pybind11, что связывает mir с ядром core, только в обратную
// сторону: здесь C++ запускает Python.
//
//   app (C++/Qt)  ──pybind11::embed──►  mir (Python)  ──pybind11 module──►  core (C++)
//
// Интерпретатор один на процесс и живёт столько же, сколько окно. Он
// поднимается в главном потоке, после чего GIL отпускается: питоновский
// код выполняется в рабочем потоке (PipelineWorker), и каждый вызов
// захватывает GIL сам (gil_scoped_acquire).

#include <QString>
#include <QStringList>
#include <QVariantMap>

#include <functional>
#include <memory>

namespace pybind11 {
class scoped_interpreter;
class gil_scoped_release;
}  // namespace pybind11

namespace mir {

// Где искать Python и пакет mir.
struct RuntimeLayout {
    QString home;             // PYTHONHOME: стандартная библиотека
    QString executable;       // python.exe: sys.executable для дочерних процессов
    QStringList searchPaths;  // полный sys.path — у дистрибутива
    QStringList extraPaths;   // в начало sys.path: папка проекта (пакет mir)
    QStringList sitePaths;    // в конец sys.path: site-packages интерпретатора сборки
    bool bundled = false;     // Python лежит рядом с программой (дистрибутив, #45)

    // Дистрибутив: папка python/ рядом с программой. Иначе — Python, с
    // которым программу собрали (пути вписаны при сборке), или переменные
    // MIR_PYTHONHOME и MIR_SOURCE_DIR.
    static RuntimeLayout detect(const QString& appDir);
    QString describe() const;
};

class PythonRuntime {
public:
    using LogFn = std::function<void(const QString&)>;

    // Поднять интерпретатор. При ошибке — пустой указатель и текст в error.
    static std::unique_ptr<PythonRuntime> start(const RuntimeLayout& layout, QString* error);
    ~PythonRuntime();

    PythonRuntime(const PythonRuntime&) = delete;
    PythonRuntime& operator=(const PythonRuntime&) = delete;

    // Журнал в файл и в окно, потоки вывода, запуск процессов без консоли
    // (mir.app_runtime.prepare). Возвращает путь к файлу журнала.
    QString prepare(const QString& logDir, LogFn log, QString* error);

    // Самопроверка установленной программы (mir.app_runtime.self_test).
    QVariantMap selfTest(QString* error);

    QString version() const { return version_; }

private:
    PythonRuntime() = default;

    std::unique_ptr<pybind11::scoped_interpreter> interpreter_;
    std::unique_ptr<pybind11::gil_scoped_release> released_;
    LogFn log_;
    QString version_;
};

}  // namespace mir
