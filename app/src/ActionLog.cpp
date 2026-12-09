#include "ActionLog.h"

#include <QAbstractButton>
#include <QAbstractSlider>
#include <QAbstractSpinBox>
#include <QApplication>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QDropEvent>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QKeyEvent>
#include <QKeySequence>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QMouseEvent>
#include <QMutexLocker>
#include <QPointer>
#include <QPushButton>
#include <QRegularExpression>
#include <QScreen>
#include <QScrollBar>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QSysInfo>
#include <QTabBar>
#include <QTabWidget>
#include <QTextDocument>
#include <QTextDocumentFragment>
#include <QTime>
#include <QTimer>
#include <QToolButton>
#include <QUrl>
#include <QWheelEvent>

namespace mir {

ActionLog* ActionLog::active_ = nullptr;

namespace {

const char* const kHooked = "_mirActionLogHooked";
const char* const kTouched = "_mirActionLogTouched";
const char* const kPreLogged = "_mirActionLogPreLogged";

QString className(const QObject* object) {
    QString name = QString::fromLatin1(object->metaObject()->className());
    if (name.startsWith(QLatin1String("mir::"))) name = name.mid(5);
    return name;
}

QString plainText(const QString& text) {
    if (Qt::mightBeRichText(text)) return QTextDocumentFragment::fromHtml(text).toPlainText();
    return text;
}

// «&Сохранить» → «Сохранить», «&&» → «&»: так текст кнопки виден на экране.
QString buttonText(QString text) {
    text.replace(QStringLiteral("&&"), QString(QChar(0x1)));
    text.remove(QLatin1Char('&'));
    text.replace(QChar(0x1), QLatin1Char('&'));
    return text;
}

bool layoutContains(QLayoutItem* item, const QWidget* widget) {
    if (!item) return false;
    if (item->widget() == widget) return true;
    if (QLayout* inner = item->layout()) {
        for (int i = 0; i < inner->count(); ++i) {
            if (layoutContains(inner->itemAt(i), widget)) return true;
        }
    }
    return false;
}

QString labelOf(QLayoutItem* item) {
    if (!item || !item->widget()) return QString();
    const auto* label = qobject_cast<const QLabel*>(item->widget());
    if (!label) return QString();
    QString text = plainText(label->text()).trimmed();
    if (text.endsWith(QLatin1Char(':'))) text.chop(1);
    return text;
}

// Подпись поля в форме (QFormLayout) или в сетке, где подпись — в первом
// столбце той же строки (панель поправок).
QString labelIn(QLayout* layout, const QWidget* widget) {
    if (!layout) return QString();
    if (auto* form = qobject_cast<QFormLayout*>(layout)) {
        for (int row = 0; row < form->rowCount(); ++row) {
            if (layoutContains(form->itemAt(row, QFormLayout::FieldRole), widget)) {
                return labelOf(form->itemAt(row, QFormLayout::LabelRole));
            }
        }
    }
    if (auto* grid = qobject_cast<QGridLayout*>(layout)) {
        for (int i = 0; i < grid->count(); ++i) {
            if (!layoutContains(grid->itemAt(i), widget)) continue;
            int row = 0, column = 0, rowSpan = 0, columnSpan = 0;
            grid->getItemPosition(i, &row, &column, &rowSpan, &columnSpan);
            return column > 0 ? labelOf(grid->itemAtPosition(row, 0)) : QString();
        }
    }
    for (int i = 0; i < layout->count(); ++i) {
        if (QLayout* inner = layout->itemAt(i)->layout()) {
            const QString found = labelIn(inner, widget);
            if (!found.isEmpty()) return found;
        }
    }
    return QString();
}

QString fieldLabel(const QWidget* widget) {
    // Сам виджет или его родитель: строка ввода внутри поля с числом.
    const QWidget* current = widget;
    for (int depth = 0; depth < 2 && current && !current->isWindow(); ++depth) {
        const QWidget* parent = current->parentWidget();
        if (!parent) break;
        const QString found = labelIn(parent->layout(), current);
        if (!found.isEmpty()) return found;
        current = parent;
    }
    return QString();
}

QString ownName(const QWidget* widget) {
    if (const auto* button = qobject_cast<const QAbstractButton*>(widget)) {
        const QString text = buttonText(button->text()).trimmed();
        return text.isEmpty() ? plainText(button->toolTip()) : text;
    }
    if (const auto* group = qobject_cast<const QGroupBox*>(widget)) return group->title();
    if (const auto* label = qobject_cast<const QLabel*>(widget)) return plainText(label->text());
    return QString();
}

// Щелчки по этим виджетам пишутся их сигналами (нажата кнопка, выбран
// пункт, введено значение), а не щелчком мыши.
bool interactive(const QWidget* widget) {
    for (const QWidget* current = widget; current; current = current->parentWidget()) {
        if (qobject_cast<const QAbstractButton*>(current) || qobject_cast<const QComboBox*>(current) ||
            qobject_cast<const QTabBar*>(current) || qobject_cast<const QMenu*>(current) ||
            qobject_cast<const QLineEdit*>(current) ||
            qobject_cast<const QAbstractSpinBox*>(current) ||
            qobject_cast<const QAbstractSlider*>(current)) {
            return true;
        }
    }
    return false;
}

bool worthLogging(const QKeyEvent* key) {
    switch (key->key()) {
        case Qt::Key_Shift:
        case Qt::Key_Control:
        case Qt::Key_Alt:
        case Qt::Key_AltGr:
        case Qt::Key_Meta:
        case Qt::Key_CapsLock:
        case Qt::Key_NumLock:
            return false;
        case Qt::Key_Return:
        case Qt::Key_Enter:
        case Qt::Key_Escape:
        case Qt::Key_Delete:
            return true;
        default:
            break;
    }
    if (key->key() >= Qt::Key_F1 && key->key() <= Qt::Key_F35) return true;
    // Буквы и цифры не пишутся: итог поля попадает в журнал целиком.
    return (key->modifiers() & (Qt::ControlModifier | Qt::AltModifier | Qt::MetaModifier)) != 0;
}

QString stateName(Qt::WindowStates state) {
    if (state & Qt::WindowMinimized) return QStringLiteral("minimized");
    if (state & Qt::WindowFullScreen) return QStringLiteral("fullscreen");
    if (state & Qt::WindowMaximized) return QStringLiteral("maximized");
    return QStringLiteral("normal");
}

QString field(QString text) {
    text.replace(QLatin1Char('\t'), QLatin1Char(' '));
    text.replace(QLatin1Char('\r'), QLatin1Char(' '));
    text.replace(QLatin1Char('\n'), QLatin1Char(' '));
    return text;
}

}  // namespace

ActionLog::ActionLog(QObject* parent) : QObject(parent) {}

ActionLog::~ActionLog() {
    if (file_.isOpen()) {
        enabled_ = true;  // «quit» пишется и при выключенной записи: по нему видно, что выход штатный
        write(QStringLiteral("app"), QStringLiteral("quit"));
        file_.close();
    }
    if (active_ == this) active_ = nullptr;
}

bool ActionLog::open(const QString& directory, int keepDays, int keepFiles) {
    QDir dir(directory);
    if (!dir.mkpath(QStringLiteral("."))) return false;

    // Имена с датой и временем: по имени файлы идут по порядку запусков.
    const QFileInfoList old = dir.entryInfoList({QStringLiteral("actions-*.log")}, QDir::Files,
                                                QDir::Name);
    if (!old.isEmpty()) {
        QFile last(old.last().absoluteFilePath());
        if (last.open(QIODevice::ReadOnly)) {
            last.seek(qMax<qint64>(0, last.size() - 512));
            if (!last.readAll().contains("\tapp\tquit")) previousUnfinished_ = old.last().fileName();
        }
    }
    const QDateTime limit = QDateTime::currentDateTime().addDays(-keepDays);
    for (qsizetype i = 0; i < old.size(); ++i) {
        const bool tooMany = old.size() - i >= keepFiles;  // место для нового файла
        if (tooMany || old.at(i).lastModified() < limit) QFile::remove(old.at(i).absoluteFilePath());
    }

    const QString stamp = QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd-HHmmss"));
    QString name = QStringLiteral("actions-%1.log").arg(stamp);
    for (int copy = 2; dir.exists(name); ++copy) {
        name = QStringLiteral("actions-%1-%2.log").arg(stamp).arg(copy);
    }
    file_.setFileName(dir.filePath(name));
    if (!file_.open(QIODevice::WriteOnly | QIODevice::Text)) return false;
    active_ = this;
    clock_.start();

    QStringList header;
    header << QStringLiteral("# MIR %1 · Qt %2 · %3 (%4) · %5")
                  .arg(QCoreApplication::applicationVersion(), QString::fromLatin1(qVersion()),
                       QSysInfo::prettyProductName(), QSysInfo::kernelVersion(),
                       QSysInfo::currentCpuArchitecture());
    if (const QScreen* screen = QGuiApplication::primaryScreen()) {
        header << QStringLiteral("# экран %1×%2, масштаб %3 %")
                      .arg(screen->size().width())
                      .arg(screen->size().height())
                      .arg(qRound(screen->devicePixelRatio() * 100));
    }
    header << QStringLiteral("# столбцы: время · секунды от запуска · событие · где · подробности");
    file_.write(header.join(QLatin1Char('\n')).toUtf8() + "\n");
    file_.flush();

    write(QStringLiteral("app"), QStringLiteral("start"),
          clean(QCoreApplication::arguments().mid(1).join(QLatin1Char(' ')), 1000));
    if (!previousUnfinished_.isEmpty()) {
        write(QStringLiteral("app"), QStringLiteral("previous-run-unfinished"), previousUnfinished_);
    }
    return true;
}

QString ActionLog::path() const { return file_.fileName(); }

QString ActionLog::folder() {
    return QDir(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation))
        .filePath(QStringLiteral("logs"));
}

void ActionLog::install() {
    if (qApp) qApp->installEventFilter(this);
}

void ActionLog::setSettingsSource(std::function<QVariantMap()> source) {
    settingsSource_ = std::move(source);
    settings_ = settingsSource_ ? settingsSource_() : QVariantMap();
    for (auto it = settings_.cbegin(); it != settings_.cend(); ++it) {
        write(QStringLiteral("setting"), it.key(),
              QStringLiteral("= ") + clean(it.value().toString(), 200));
    }
}

void ActionLog::note(const QString& kind, const QString& text) {
    if (!active_) return;
    active_->write(kind, QStringLiteral("—"), clean(text, 2000));
    // Сохранение файла меняет папку по умолчанию: изменение настроек
    // пишется сразу за ним, а не при закрытии следующего окна.
    if (kind != QLatin1String("journal") && kind != QLatin1String("stage")) {
        active_->checkSettings();
    }
}

void ActionLog::setEnabled(bool enabled) {
    if (!active_) return;
    {
        QMutexLocker lock(&active_->mutex_);
        if (active_->enabled_ == enabled) return;  // «OK» в настройках без перемены — не событие
    }
    if (!enabled) active_->write(QStringLiteral("app"), QStringLiteral("log-paused"));
    {
        QMutexLocker lock(&active_->mutex_);
        active_->enabled_ = enabled;
    }
    if (enabled) active_->write(QStringLiteral("app"), QStringLiteral("log-resumed"));
}

QString ActionLog::clean(const QString& text, int limit) {
    // Пароль в адресе прокси: http://user:secret@host → http://user:***@host.
    static const QRegularExpression credentials(QStringLiteral("(\\w+://[^:/@\\s]+):[^@\\s]+@"));
    QString out = text;
    out.replace(credentials, QStringLiteral("\\1:***@"));
    const QString home = QDir::homePath();
    if (home.size() > 1) {
        out.replace(QDir::toNativeSeparators(home), QStringLiteral("~"), Qt::CaseInsensitive);
        out.replace(home, QStringLiteral("~"), Qt::CaseInsensitive);
    }
    out = out.simplified();
    if (limit > 1 && out.size() > limit) {
        out.truncate(limit - 1);
        out += QChar(0x2026);
    }
    return out;
}

QString ActionLog::describe(const QWidget* widget) {
    if (!widget) return QStringLiteral("—");
    // Крестик «очистить» внутри строки ввода — служебный класс без имени.
    if (className(widget) == QLatin1String("QLineEditIconButton") && widget->parentWidget()) {
        return QStringLiteral("кнопка очистки: ") + describe(widget->parentWidget());
    }
    QString name = ownName(widget);
    if (name.trimmed().isEmpty()) name = fieldLabel(widget);
    if (name.trimmed().isEmpty()) {
        if (const auto* edit = qobject_cast<const QLineEdit*>(widget)) name = edit->placeholderText();
    }
    QString text = className(widget);
    const QString object = widget->objectName();
    if (!object.isEmpty() && !object.startsWith(QLatin1String("qt_"))) {
        text += QLatin1Char('#') + object;
    }
    name = clean(name, 80);
    if (!name.isEmpty()) text += QStringLiteral(" «") + name + QStringLiteral("»");

    // Где: окно, вкладка, рамка с заголовком.
    QStringList where;
    for (const QWidget* current = widget->parentWidget(); current;
         current = current->parentWidget()) {
        if (const auto* group = qobject_cast<const QGroupBox*>(current)) {
            if (!group->title().isEmpty()) where.prepend(clean(group->title(), 60));
        }
        const QWidget* up = current->parentWidget();
        if (up && qobject_cast<const QStackedWidget*>(up)) {
            if (const auto* tabs = qobject_cast<const QTabWidget*>(up->parentWidget())) {
                const int index = tabs->indexOf(const_cast<QWidget*>(current));
                if (index >= 0) where.prepend(clean(buttonText(tabs->tabText(index)), 60));
            }
        }
        if (current->isWindow()) {
            QString window = className(current);
            const QString windowName = current->objectName();
            if (!windowName.isEmpty() && !windowName.startsWith(QLatin1String("qt_"))) {
                window += QLatin1Char('#') + windowName;
            }
            where.prepend(window);
            break;
        }
    }
    if (!where.isEmpty()) text += QStringLiteral(" — ") + where.join(QStringLiteral(" › "));
    return text;
}

void ActionLog::write(const QString& kind, const QString& target, const QString& details) {
    QMutexLocker lock(&mutex_);
    if (!enabled_ || !file_.isOpen()) return;
    QString line = QTime::currentTime().toString(QStringLiteral("HH:mm:ss.zzz"));
    line += QStringLiteral("\t+") + QString::number(double(clock_.elapsed()) / 1000.0, 'f', 3);
    line += QLatin1Char('\t') + field(kind) + QLatin1Char('\t') + field(target);
    if (!details.isEmpty()) line += QLatin1Char('\t') + field(details);
    line += QLatin1Char('\n');
    file_.write(line.toUtf8());
    file_.flush();  // запись сразу на диск: при аварии журнал не теряется
}

bool ActionLog::seen(QEvent* event) {
    // Необработанный щелчок Qt передаёт родителю — тем же событием или его
    // копией с той же отметкой времени. В журнал идёт только первое.
    quint64 stamp = 0;
    quint64 signature = 0;
    if (event->isInputEvent()) stamp = static_cast<QInputEvent*>(event)->timestamp();
    if (event->type() == QEvent::KeyPress) {
        const auto* key = static_cast<QKeyEvent*>(event);
        signature = (quint64(key->modifiers()) << 32) | quint64(uint(key->key()));
    } else if (event->type() == QEvent::MouseButtonPress ||
               event->type() == QEvent::MouseButtonDblClick) {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        const QPoint at = mouse->globalPosition().toPoint();
        signature = (quint64(uint(at.x())) << 32) ^ quint64(uint(at.y())) ^ quint64(mouse->button());
    }
    const bool same = event->type() == lastType_ && signature == lastSignature_ &&
                      (stamp != 0 ? stamp == lastStamp_ : event == lastEvent_);
    lastEvent_ = event;
    lastType_ = event->type();
    lastStamp_ = stamp;
    lastSignature_ = signature;
    return same;
}

void ActionLog::markTouched(QObject* target) {
    // Поле с числом пишется по окончании ввода, но только если его трогал
    // человек: значение, выставленное программой, — не действие.
    QObject* current = target;
    for (int depth = 0; current && depth < 4; ++depth, current = current->parent()) {
        if (qobject_cast<QAbstractSpinBox*>(current)) {
            current->setProperty(kTouched, true);
            return;
        }
    }
}

void ActionLog::hook(QWidget* widget) {
    if (widget->property(kHooked).toBool()) return;
    widget->setProperty(kHooked, true);

    if (auto* button = qobject_cast<QAbstractButton*>(widget)) {
        connect(button, &QAbstractButton::clicked, this, [this, button](bool checked) {
            // Щелчок мышью уже записан при отпускании кнопки — до того,
            // как её обработчик открыл диалог. Здесь — клавиатура и прочее.
            if (button->property(kPreLogged).toBool()) {
                button->setProperty(kPreLogged, false);
                return;
            }
            logButton(button, checked);
        });
    } else if (auto* combo = qobject_cast<QComboBox*>(widget)) {
        connect(combo, &QComboBox::activated, this, [this, combo](int index) {
            write(QStringLiteral("select"), describe(combo), clean(combo->itemText(index), 120));
        });
    } else if (auto* spin = qobject_cast<QAbstractSpinBox*>(widget)) {
        connect(spin, &QAbstractSpinBox::editingFinished, this, [this, spin]() {
            if (!spin->property(kTouched).toBool()) return;
            spin->setProperty(kTouched, false);
            write(QStringLiteral("value"), describe(spin), clean(spin->text(), 60));
        });
    } else if (auto* edit = qobject_cast<QLineEdit*>(widget)) {
        // Строка внутри поля с числом или списка пишется своим владельцем.
        QWidget* owner = edit->parentWidget();
        if (qobject_cast<QAbstractSpinBox*>(owner) || qobject_cast<QComboBox*>(owner)) return;
        connect(edit, &QLineEdit::textEdited, this,
                [edit]() { edit->setProperty(kTouched, true); });
        connect(edit, &QLineEdit::editingFinished, this, [this, edit]() {
            if (!edit->property(kTouched).toBool()) return;
            edit->setProperty(kTouched, false);
            const QString value = edit->echoMode() == QLineEdit::Normal ? clean(edit->text(), 500)
                                                                       : QStringLiteral("***");
            write(QStringLiteral("input"), describe(edit), value);
        });
    } else if (auto* slider = qobject_cast<QAbstractSlider*>(widget)) {
        if (qobject_cast<QScrollBar*>(slider)) return;  // прокрутка — шум
        connect(slider, &QAbstractSlider::sliderReleased, this, [this, slider]() {
            write(QStringLiteral("value"), describe(slider), QString::number(slider->value()));
        });
        connect(slider, &QAbstractSlider::actionTriggered, this, [this, slider](int action) {
            if (action == QAbstractSlider::SliderNoAction || action == QAbstractSlider::SliderMove) {
                return;  // перетаскивание: значение пишется, когда ползунок отпущен
            }
            // Сигнал приходит до смены значения.
            QPointer<QAbstractSlider> guard(slider);
            QTimer::singleShot(0, this, [this, guard]() {
                if (guard) write(QStringLiteral("value"), describe(guard), QString::number(guard->value()));
            });
        });
    } else if (auto* bar = qobject_cast<QTabBar*>(widget)) {
        connect(bar, &QTabBar::tabBarClicked, this, [this, bar](int index) {
            if (index >= 0) {
                write(QStringLiteral("tab"), describe(bar), clean(buttonText(bar->tabText(index)), 80));
            }
        });
    } else if (auto* menu = qobject_cast<QMenu*>(widget)) {
        connect(menu, &QMenu::triggered, this, [this, menu](QAction* action) {
            // Пункт подменю сообщают и подменю, и меню над ним.
            const qint64 now = clock_.elapsed();
            if (action == lastAction_ && now - lastActionTime_ < 100) return;
            lastAction_ = action;
            lastActionTime_ = now;
            write(QStringLiteral("menu"), describe(menu), clean(buttonText(action->text()), 120));
        });
    }
}

void ActionLog::logButton(QAbstractButton* button, bool checked) {
    if (button->isCheckable()) {
        write(QStringLiteral("toggle"), describe(button),
              checked ? QStringLiteral("on") : QStringLiteral("off"));
    } else {
        write(QStringLiteral("press"), describe(button));
    }
}

void ActionLog::checkSettings() {
    if (!settingsSource_) return;
    const QVariantMap now = settingsSource_();
    QStringList keys = now.keys();
    for (const QString& key : settings_.keys()) {
        if (!now.contains(key)) keys << key;
    }
    for (const QString& key : keys) {
        const QString before = settings_.value(key).toString();
        const QString after = now.value(key).toString();
        if (before != after) {
            write(QStringLiteral("setting"), key,
                  clean(before, 200) + QStringLiteral(" → ") + clean(after, 200));
        }
    }
    settings_ = now;
}

bool ActionLog::eventFilter(QObject* watched, QEvent* event) {
    if (!enabled_ || !file_.isOpen()) return false;
    const QEvent::Type type = event->type();

    if (type == QEvent::ApplicationStateChange && watched == qApp) {
        const auto state = static_cast<QApplicationStateChangeEvent*>(event)->applicationState();
        if (int(state) != lastAppState_) {
            lastAppState_ = int(state);
            QString name = QStringLiteral("inactive");  // ушёл в другую программу
            if (state == Qt::ApplicationActive) name = QStringLiteral("active");
            if (state == Qt::ApplicationHidden) name = QStringLiteral("hidden");
            if (state == Qt::ApplicationSuspended) name = QStringLiteral("suspended");
            write(QStringLiteral("app"), name);
        }
        return false;
    }
    if (!watched->isWidgetType()) return false;
    auto* widget = static_cast<QWidget*>(watched);

    switch (type) {
        case QEvent::Polish:
            hook(widget);
            break;
        case QEvent::MouseButtonPress:
        case QEvent::MouseButtonDblClick: {
            if (seen(event)) break;
            markTouched(widget);
            if (interactive(widget)) break;
            const auto* mouse = static_cast<QMouseEvent*>(event);
            QStringList details;
            if (mouse->button() == Qt::RightButton) details << QStringLiteral("right");
            if (mouse->button() == Qt::MiddleButton) details << QStringLiteral("middle");
            if (ownName(widget).trimmed().isEmpty() && fieldLabel(widget).isEmpty()) {
                // Пустое место окна: по координатам видно, куда целился человек.
                const QPoint at = mouse->position().toPoint();
                details << QStringLiteral("at %1,%2 of %3×%4")
                               .arg(at.x())
                               .arg(at.y())
                               .arg(widget->width())
                               .arg(widget->height());
            }
            write(type == QEvent::MouseButtonDblClick ? QStringLiteral("dblclick")
                                                      : QStringLiteral("click"),
                  describe(widget), details.join(QLatin1Char(' ')));
            break;
        }
        case QEvent::MouseButtonRelease: {
            // Нажатие обычной кнопки пишется здесь, до её обработчика: иначе
            // «нажата ⚙» попадала в журнал после того, как окно настроек
            // открылось и закрылось. Галочки пишутся сигналом: у них
            // щелчок засчитывается не по всей площади.
            auto* button = qobject_cast<QAbstractButton*>(widget);
            if (!button || !(qobject_cast<QPushButton*>(button) || qobject_cast<QToolButton*>(button))) {
                break;
            }
            const auto* mouse = static_cast<QMouseEvent*>(event);
            if (mouse->button() != Qt::LeftButton || !button->isEnabled() || !button->isDown() ||
                !button->rect().contains(mouse->position().toPoint())) {
                break;
            }
            logButton(button, button->isCheckable() ? !button->isChecked() : false);
            button->setProperty(kPreLogged, true);
            break;
        }
        case QEvent::KeyPress: {
            if (seen(event)) break;
            markTouched(widget);
            const auto* key = static_cast<QKeyEvent*>(event);
            if (!worthLogging(key)) break;
            write(QStringLiteral("key"), describe(widget),
                  QKeySequence(key->keyCombination()).toString(QKeySequence::PortableText));
            break;
        }
        case QEvent::Wheel: {
            markTouched(widget);
            const auto* wheel = static_cast<QWheelEvent*>(event);
            if (!(wheel->modifiers() & Qt::ControlModifier)) break;  // прокрутка — шум
            const qint64 now = clock_.elapsed();
            if (now - lastZoom_ < 700) break;  // одна отметка на движение колесом
            lastZoom_ = now;
            write(QStringLiteral("zoom"), describe(widget),
                  wheel->angleDelta().y() > 0 ? QStringLiteral("in") : QStringLiteral("out"));
            break;
        }
        case QEvent::Drop: {
            if (seen(event)) break;
            const QMimeData* mime = static_cast<QDropEvent*>(event)->mimeData();
            QStringList items;
            if (mime && mime->hasUrls()) {
                for (const QUrl& url : mime->urls()) {
                    items << (url.isLocalFile() ? QDir::toNativeSeparators(url.toLocalFile())
                                                : url.toString());
                }
            } else if (mime && mime->hasText()) {
                items << mime->text();
            }
            write(QStringLiteral("drop"), describe(widget),
                  clean(items.join(QStringLiteral(" | ")), 500));
            break;
        }
        case QEvent::Show:
        case QEvent::Hide: {
            // Сворачивание присылает «спонтанное» скрытие — оно пишется
            // сменой состояния окна ниже.
            if (!widget->isWindow() || event->spontaneous()) break;
            const Qt::WindowType kind = widget->windowType();
            if (kind == Qt::Popup || kind == Qt::ToolTip || kind == Qt::SplashScreen ||
                kind == Qt::Desktop) {
                break;
            }
            QString target = className(widget);
            const QString name = widget->objectName();
            if (!name.isEmpty() && !name.startsWith(QLatin1String("qt_"))) {
                target += QLatin1Char('#') + name;
            }
            const QString title = clean(widget->windowTitle(), 100);
            if (!title.isEmpty()) target += QStringLiteral(" «") + title + QStringLiteral("»");
            QString details;
            if (const auto* box = qobject_cast<const QMessageBox*>(widget)) {
                details = clean(plainText(box->text()) + QLatin1Char(' ') +
                                    plainText(box->informativeText()),
                                500);
            }
            write(type == QEvent::Show ? QStringLiteral("open") : QStringLiteral("close"), target,
                  details);
            if (type == QEvent::Hide) checkSettings();
            break;
        }
        case QEvent::WindowStateChange:
            if (widget->isWindow()) {
                write(QStringLiteral("window"), describe(widget), stateName(widget->windowState()));
            }
            break;
        default:
            break;
    }
    return false;
}

}  // namespace mir
