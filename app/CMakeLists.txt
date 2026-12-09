cmake_minimum_required(VERSION 3.21)
project(mir_app VERSION 0.7.1 LANGUAGES CXX)

# Настольное приложение: Qt Widgets на C++ и конвейер mir через встроенный
# Python (pybind11 embed). Сборка — app/README.md; на Windows проще
# командами `run app-setup` и `run app-build` (run.cmd).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(MIR_APP_TESTS "Собирать тесты приложения (QtTest)" ON)

# Qt 6.4 — версия в Ubuntu 24.04: так приложение собирается и в CI, и из
# пакетов системы (NF-15). QtPdf — предпросмотр нот (#43).
find_package(Qt6 6.4 REQUIRED COMPONENTS Widgets Pdf LinguistTools)

# Python — тот, в котором стоят зависимости проекта: приложение встраивает
# именно его. Без подсказки CMake берёт первый из PATH, а он часто не тот;
# поэтому `run app-build` передаёт -DPython3_EXECUTABLE явно.
find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter Development.Embed)

execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_LOOKUP)
if(NOT PYBIND11_LOOKUP EQUAL 0)
    message(FATAL_ERROR
        "pybind11 не найден в ${Python3_EXECUTABLE}.\n"
        "Установите: \"${Python3_EXECUTABLE}\" -m pip install pybind11")
endif()
find_package(pybind11 CONFIG REQUIRED PATHS "${PYBIND11_CMAKE_DIR}" NO_DEFAULT_PATH)

# Пути этого Python вписываются в программу: сборка разработчика
# запускается без настройки. У дистрибутива (#45) Python лежит рядом с
# программой, и эти пути не используются.
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
        "import sys, sysconfig; p = sysconfig.get_paths(); print(sys.base_prefix); print(p['purelib']); print(p['platlib'])"
    OUTPUT_VARIABLE MIR_PYTHON_INFO
    OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REPLACE "\n" ";" MIR_PYTHON_INFO "${MIR_PYTHON_INFO}")
list(GET MIR_PYTHON_INFO 0 MIR_PYTHON_HOME)
list(GET MIR_PYTHON_INFO 1 MIR_PYTHON_PURELIB)
list(GET MIR_PYTHON_INFO 2 MIR_PYTHON_PLATLIB)
get_filename_component(MIR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
file(TO_CMAKE_PATH "${MIR_PYTHON_HOME}" MIR_PYTHON_HOME)
file(TO_CMAKE_PATH "${MIR_PYTHON_PURELIB}" MIR_PYTHON_PURELIB)
file(TO_CMAKE_PATH "${MIR_PYTHON_PLATLIB}" MIR_PYTHON_PLATLIB)
file(TO_CMAKE_PATH "${Python3_EXECUTABLE}" MIR_PYTHON_EXECUTABLE)
message(STATUS "Встроенный Python: ${MIR_PYTHON_HOME} (${Python3_VERSION})")

set(MIR_APP_SOURCES
    src/ActionLog.cpp src/ActionLog.h
    src/AppSettings.cpp src/AppSettings.h
    src/Backend.cpp src/Backend.h
    src/InstallDialog.cpp src/InstallDialog.h
    src/LogSink.h
    src/MainWindow.cpp src/MainWindow.h
    src/PdfPreview.cpp src/PdfPreview.h
    src/PipelineWorker.cpp src/PipelineWorker.h
    src/ResultPanel.cpp src/ResultPanel.h
    src/SettingsDialog.cpp src/SettingsDialog.h
    src/StagePanel.cpp src/StagePanel.h
    src/Terminology.cpp src/Terminology.h)
set(MIR_PYTHON_SOURCES
    src/PythonBackend.cpp src/PythonBackend.h
    src/PythonConvert.cpp src/PythonConvert.h
    src/PythonRuntime.cpp src/PythonRuntime.h)

function(mir_warnings target)
    if(MSVC)
        # /utf-8 — исходники в UTF-8: без ключа MSVC читает их в cp1251.
        target_compile_options(${target} PRIVATE /W4 /utf-8 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# Окно без Python: его тесты идут с поддельным конвейером.
add_library(mir_app_ui STATIC ${MIR_APP_SOURCES})
target_include_directories(mir_app_ui PUBLIC src)
target_link_libraries(mir_app_ui PUBLIC Qt6::Widgets Qt6::Pdf)
mir_warnings(mir_app_ui)

# Мост к Python.
add_library(mir_app_python STATIC ${MIR_PYTHON_SOURCES})
target_include_directories(mir_app_python PUBLIC src)
target_link_libraries(mir_app_python PUBLIC mir_app_ui pybind11::embed)
# Как советует pybind11: его типы скрыты, и члены классов с ними — тоже.
set_target_properties(mir_app_python PROPERTIES CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(mir_app_python PRIVATE
    MIR_PYTHON_HOME="${MIR_PYTHON_HOME}"
    MIR_PYTHON_EXECUTABLE="${MIR_PYTHON_EXECUTABLE}"
    MIR_PYTHON_PATHS="${MIR_PYTHON_PURELIB}|${MIR_PYTHON_PLATLIB}"
    MIR_SOURCE_DIR="${MIR_SOURCE_DIR}")
mir_warnings(mir_app_python)

set(MIR_APP_RESOURCES resources/resources.qrc)
if(WIN32)
    list(APPEND MIR_APP_RESOURCES resources/mir.rc)
endif()
qt_add_executable(mir_app WIN32 src/main.cpp ${MIR_APP_RESOURCES})
set_target_properties(mir_app PROPERTIES OUTPUT_NAME "MIR")
target_link_libraries(mir_app PRIVATE mir_app_python)
target_compile_definitions(mir_app PRIVATE MIR_APP_VERSION="${PROJECT_VERSION}")
mir_warnings(mir_app)

# Перевод (#44): строки в коде — по-английски в tr(), русский — в
# i18n/mir_ru.ts. lupdate обновляет .ts по исходникам (цель
# update_translations), lrelease собирает .qm прямо в ресурсы программы.
# С Qt 6.7 команда по умолчанию откладывается до конца файла, и список
# .qm появился бы слишком поздно для qt_add_resources ниже.
set(MIR_TRANSLATIONS_NOW "")
if(Qt6_VERSION VERSION_GREATER_EQUAL 6.7)
    set(MIR_TRANSLATIONS_NOW IMMEDIATE_CALL)
endif()
qt_add_translations(mir_app
    TS_FILES i18n/mir_ru.ts
    SOURCES ${MIR_APP_SOURCES} ${MIR_PYTHON_SOURCES} src/main.cpp
    QM_FILES_OUTPUT_VARIABLE MIR_QM_FILES
    LUPDATE_OPTIONS -no-obsolete -locations none
    ${MIR_TRANSLATIONS_NOW})
# .qm — в ресурсы программы (и снимков окна ниже): файл перевода не
# потеряется при копировании программы.
qt_add_resources(mir_app mir_translations
    PREFIX /i18n
    BASE "${CMAKE_CURRENT_BINARY_DIR}"
    FILES ${MIR_QM_FILES})

if(WIN32)
    # Сборка разработчика запускается из папки сборки: рядом с программой
    # нужна библиотека Python того интерпретатора, с которым она собрана.
    get_filename_component(MIR_PYTHON_DLL_DIR "${Python3_EXECUTABLE}" DIRECTORY)
    file(GLOB MIR_PYTHON_DLLS "${MIR_PYTHON_DLL_DIR}/python3*.dll")
    foreach(dll ${MIR_PYTHON_DLLS})
        add_custom_command(TARGET mir_app POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}" "$<TARGET_FILE_DIR:mir_app>")
    endforeach()
endif()

if(MIR_APP_TESTS)
    enable_testing()
    find_package(Qt6 REQUIRED COMPONENTS Test)
    function(mir_app_test name)
        add_executable(${name} tests/${name}.cpp ${ARGN})
        target_link_libraries(${name} PRIVATE mir_app_ui Qt6::Test)
        mir_warnings(${name})
        add_test(NAME ${name} COMMAND ${name})
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    endfunction()
    mir_app_test(test_terminology)
    mir_app_test(test_settings)
    mir_app_test(test_stage_panel)
    mir_app_test(test_pdf_preview)
    mir_app_test(test_main_window tests/FakeBackend.h)
    mir_app_test(test_action_log)

    add_executable(test_python_bridge tests/test_python_bridge.cpp)
    target_link_libraries(test_python_bridge PRIVATE mir_app_python Qt6::Test)
    set_target_properties(test_python_bridge PROPERTIES CXX_VISIBILITY_PRESET hidden)
    mir_warnings(test_python_bridge)
    add_test(NAME test_python_bridge COMMAND test_python_bridge)
    set_tests_properties(test_python_bridge PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    if(WIN32)
        foreach(dll ${MIR_PYTHON_DLLS})
            add_custom_command(TARGET test_python_bridge POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${dll}"
                        "$<TARGET_FILE_DIR:test_python_bridge>")
        endforeach()
    endif()

    # Снимки окна для документации (docs/ui.md): окно с поддельным
    # конвейером в каждом состоянии — старт, обработка, результат, ошибка.
    add_executable(mir_screenshots tests/screenshots.cpp tests/FakeBackend.h
                   resources/resources.qrc)
    target_link_libraries(mir_screenshots PRIVATE mir_app_ui Qt6::Test)
    qt_add_resources(mir_screenshots mir_screenshot_translations
        PREFIX /i18n
        BASE "${CMAKE_CURRENT_BINARY_DIR}"
        FILES ${MIR_QM_FILES})
endif()
