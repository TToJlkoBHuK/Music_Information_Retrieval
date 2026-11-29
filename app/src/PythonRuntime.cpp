#include "PythonRuntime.h"

#include "PythonConvert.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QProcessEnvironment>

namespace pyb = pybind11;

// Пути Python, с которым программа собрана. Вписываются CMake
// (app/CMakeLists.txt): так сборка разработчика запускается без настройки.
#ifndef MIR_PYTHON_HOME
#define MIR_PYTHON_HOME ""
#endif
#ifndef MIR_PYTHON_EXECUTABLE
#define MIR_PYTHON_EXECUTABLE ""
#endif
#ifndef MIR_PYTHON_PATHS
#define MIR_PYTHON_PATHS ""
#endif
#ifndef MIR_SOURCE_DIR
#define MIR_SOURCE_DIR ""
#endif

namespace mir {

namespace {

QString envOr(const char* name, const char* fallback) {
    const QString value = QProcessEnvironment::systemEnvironment().value(QString::fromLatin1(name));
    return value.isEmpty() ? QString::fromUtf8(fallback) : value;
}

// Есть ли по этому пути стандартная библиотека. Без неё Python не
// стартует, а сообщение самого интерпретатора («failed to get the Python
// codec of the filesystem encoding») ничего не говорит пользователю.
bool hasStandardLibrary(const RuntimeLayout& layout) {
    if (layout.bundled) {
        for (const QString& path : layout.searchPaths) {
            if (path.endsWith(QStringLiteral(".zip")) && QFileInfo::exists(path)) return true;
        }
    }
    const QDir home(layout.home);
    const QString version = QStringLiteral("python%1.%2").arg(PY_MAJOR_VERSION).arg(PY_MINOR_VERSION);
    return home.exists(QStringLiteral("Lib/os.py")) ||
           home.exists(QStringLiteral("lib/%1/os.py").arg(version));
}

bool setString(PyConfig* config, wchar_t** field, const QString& value, QString* error) {
    if (value.isEmpty()) return true;
    const std::wstring wide = QDir::toNativeSeparators(value).toStdWString();
    const PyStatus status = PyConfig_SetString(config, field, wide.c_str());
    if (PyStatus_Exception(status)) {
        *error = QString::fromUtf8(status.err_msg ? status.err_msg : "PyConfig_SetString");
        return false;
    }
    return true;
}

}  // namespace

RuntimeLayout RuntimeLayout::detect(const QString& appDir) {
    RuntimeLayout layout;
    const QDir app(appDir);
    const QString bundled = app.filePath(QStringLiteral("python"));
    if (QFileInfo(bundled).isDir()) {
        // Дистрибутив (#45): встраиваемый Python из python.org рядом с
        // программой, пакет mir и config/ — в lib/.
        const QDir python(bundled);
        layout.bundled = true;
        layout.home = bundled;
        for (const QString& zip : python.entryList({QStringLiteral("python3*.zip")}, QDir::Files)) {
            layout.searchPaths << python.filePath(zip);
        }
        layout.searchPaths << bundled << python.filePath(QStringLiteral("Lib/site-packages"))
                           << app.filePath(QStringLiteral("lib"));
#ifdef Q_OS_WIN
        layout.executable = python.filePath(QStringLiteral("python.exe"));
#else
        layout.executable = python.filePath(QStringLiteral("bin/python3"));
#endif
        return layout;
    }
    layout.home = envOr("MIR_PYTHONHOME", MIR_PYTHON_HOME);
    layout.executable = envOr("MIR_PYTHON", MIR_PYTHON_EXECUTABLE);
    const QString source = envOr("MIR_SOURCE_DIR", MIR_SOURCE_DIR);
    if (!source.isEmpty()) layout.extraPaths << source;
    for (const QString& path :
         QString::fromUtf8(MIR_PYTHON_PATHS).split(QLatin1Char('|'), Qt::SkipEmptyParts)) {
        if (!layout.sitePaths.contains(path)) layout.sitePaths << path;
    }
    return layout;
}

QString RuntimeLayout::describe() const {
    QStringList lines;
    lines << QStringLiteral("home: %1").arg(home)
          << QStringLiteral("executable: %1").arg(executable)
          << QStringLiteral("bundled: %1").arg(bundled ? QStringLiteral("yes") : QStringLiteral("no"));
    for (const QString& path : searchPaths) lines << QStringLiteral("path: %1").arg(path);
    for (const QString& path : extraPaths) lines << QStringLiteral("extra: %1").arg(path);
    for (const QString& path : sitePaths) lines << QStringLiteral("site: %1").arg(path);
    return lines.join(QLatin1Char('\n'));
}

std::unique_ptr<PythonRuntime> PythonRuntime::start(const RuntimeLayout& layout, QString* error) {
    if (layout.home.isEmpty() || !hasStandardLibrary(layout)) {
        *error = QCoreApplication::translate(
                     "mir::PythonRuntime",
                     "Python standard library was not found. The program is installed "
                     "incompletely or was built with another Python.")
                 + QStringLiteral("\n\n") + layout.describe();
        return nullptr;
    }

    // UTF-8 во всём: пути с кириллицей и чтение файлов без явной кодировки
    // на русской Windows иначе шли бы через cp1251 (NF-11).
    PyPreConfig preconfig;
    if (layout.bundled) {
        PyPreConfig_InitIsolatedConfig(&preconfig);
    } else {
        PyPreConfig_InitPythonConfig(&preconfig);
    }
    preconfig.utf8_mode = 1;
    PyStatus status = Py_PreInitialize(&preconfig);
    if (PyStatus_Exception(status)) {
        *error = QString::fromUtf8(status.err_msg ? status.err_msg : "Py_PreInitialize");
        return nullptr;
    }

    PyConfig config;
    if (layout.bundled) {
        // Изолированно: установленный у пользователя Python и его
        // PYTHONPATH не должны подмешивать свои пакеты.
        PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode = 0;  // в Program Files писать нельзя
    } else {
        PyConfig_InitPythonConfig(&config);
    }
    config.install_signal_handlers = 0;
    config.parse_argv = 0;
    if (!setString(&config, &config.home, layout.home, error) ||
        !setString(&config, &config.executable, layout.executable, error)) {
        PyConfig_Clear(&config);
        return nullptr;
    }
    if (layout.bundled) {
        config.module_search_paths_set = 1;
        for (const QString& path : layout.searchPaths) {
            const std::wstring wide = QDir::toNativeSeparators(path).toStdWString();
            status = PyWideStringList_Append(&config.module_search_paths, wide.c_str());
            if (PyStatus_Exception(status)) {
                *error = QString::fromUtf8(status.err_msg ? status.err_msg : "module_search_paths");
                PyConfig_Clear(&config);
                return nullptr;
            }
        }
    }

    std::unique_ptr<PythonRuntime> runtime(new PythonRuntime());
    try {
        runtime->interpreter_ =
            std::make_unique<pyb::scoped_interpreter>(&config, 0, nullptr, false);
    } catch (const std::exception& exc) {
        *error = QString::fromUtf8(exc.what()) + QStringLiteral("\n\n") + layout.describe();
        return nullptr;
    }

    try {
        pyb::module_ sys = pyb::module_::import("sys");
        pyb::list path = sys.attr("path");
        // Папка проекта — в начало: пакет mir берётся из неё, а не из
        // случайно установленной копии.
        for (auto it = layout.extraPaths.crbegin(); it != layout.extraPaths.crend(); ++it) {
            path.insert(0, py::str(QDir::toNativeSeparators(*it)));
        }
        // site-packages — в конец, как у обычного python.exe: стандартная
        // библиотека главнее. В начале пути старый пакет с PyPI под именем
        // стандартного модуля (например, logging для Python 2) подменял бы
        // его, и импорт падал бы с SyntaxError.
        QStringList present;
        for (const auto& item : path) {
            present << QDir::cleanPath(QDir::fromNativeSeparators(py::qstring(item))).toLower();
        }
        for (const QString& site : layout.sitePaths) {
            const QString key = QDir::cleanPath(QDir::fromNativeSeparators(site)).toLower();
            if (!present.contains(key)) {
                path.append(py::str(QDir::toNativeSeparators(site)));
                present << key;
            }
        }
        runtime->version_ = py::qstring(sys.attr("version")).section(QLatin1Char(' '), 0, 0);
        pyb::module_::import("mir.pipeline");  // пакет на месте и импортируется
    } catch (pyb::error_already_set& exc) {
        const py::ErrorText text = py::describe(exc);
        *error = QCoreApplication::translate("mir::PythonRuntime",
                                             "The mir package could not be imported.") +
                 QStringLiteral("\n\n") + text.details + QStringLiteral("\n\n") + layout.describe();
        return nullptr;
    }
    // Дальше Python вызывается из рабочего потока: главный отпускает GIL.
    runtime->released_ = std::make_unique<pyb::gil_scoped_release>();
    return runtime;
}

PythonRuntime::~PythonRuntime() {
    released_.reset();  // вернуть GIL главному потоку
    if (interpreter_) {
        try {
            // Обработчик журнала держит функцию C++, а окна уже нет.
            pyb::module_::import("mir.app_runtime").attr("shutdown")();
        } catch (pyb::error_already_set&) {
        }
    }
    interpreter_.reset();
}

QString PythonRuntime::prepare(const QString& logDir, LogFn log, QString* error) {
    log_ = std::move(log);
    pyb::gil_scoped_acquire gil;
    try {
        pyb::object callback = pyb::none();
        if (log_) {
            LogFn sink = log_;
            callback = pyb::cpp_function([sink](const pyb::str& line) { sink(py::qstring(line)); });
        }
        const pyb::object path =
            pyb::module_::import("mir.app_runtime").attr("prepare")(py::str(logDir), callback);
        return py::qstring(path);
    } catch (pyb::error_already_set& exc) {
        if (error) *error = py::describe(exc).details;
        return {};
    }
}

QVariantMap PythonRuntime::selfTest(QString* error) {
    pyb::gil_scoped_acquire gil;
    try {
        return py::toVariant(pyb::module_::import("mir.app_runtime").attr("self_test")()).toMap();
    } catch (pyb::error_already_set& exc) {
        if (error) *error = py::describe(exc).details;
        return {};
    }
}

}  // namespace mir
