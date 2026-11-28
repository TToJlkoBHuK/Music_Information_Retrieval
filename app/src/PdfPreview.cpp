#include "PdfPreview.h"

#include <QApplication>
#include <QBuffer>
#include <QFile>
#include <QHBoxLayout>
#include <QLabel>
#include <QPdfDocument>
#include <QResizeEvent>
#include <QScrollArea>
#include <QScrollBar>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWheelEvent>

namespace mir {

namespace {

constexpr double kMinZoom = 0.25;
constexpr double kMaxZoom = 4.0;
constexpr double kStep = 1.25;
constexpr int kPageGap = 12;
constexpr double kPointsPerInch = 72.0;
constexpr double kScreenDpi = 96.0;

}  // namespace

PdfPreview::PdfPreview(QWidget* parent)
    : QWidget(parent), document_(new QPdfDocument(this)), buffer_(new QBuffer(this)) {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(4);

    auto* toolbar = new QHBoxLayout();
    zoomOut_ = new QToolButton(this);
    zoomOut_->setText(QStringLiteral("−"));
    zoomOut_->setToolTip(tr("Zoom out (Ctrl+wheel)"));
    zoomIn_ = new QToolButton(this);
    zoomIn_->setText(QStringLiteral("+"));
    zoomIn_->setToolTip(tr("Zoom in (Ctrl+wheel)"));
    fit_ = new QToolButton(this);
    fit_->setText(tr("Fit width"));
    fit_->setCheckable(true);
    pageInfo_ = new QLabel(this);
    toolbar->addWidget(zoomOut_);
    toolbar->addWidget(zoomIn_);
    toolbar->addWidget(fit_);
    toolbar->addStretch(1);
    toolbar->addWidget(pageInfo_);
    layout->addLayout(toolbar);

    scroll_ = new QScrollArea(this);
    scroll_->setWidgetResizable(true);
    scroll_->setAlignment(Qt::AlignHCenter | Qt::AlignTop);
    scroll_->setObjectName(QStringLiteral("previewArea"));
    pages_ = new QWidget(scroll_);
    pagesLayout_ = new QVBoxLayout(pages_);
    pagesLayout_->setSpacing(kPageGap);
    pagesLayout_->setAlignment(Qt::AlignHCenter | Qt::AlignTop);
    message_ = new QLabel(pages_);
    message_->setWordWrap(true);
    message_->setAlignment(Qt::AlignCenter);
    message_->setObjectName(QStringLiteral("previewMessage"));
    pagesLayout_->addWidget(message_);
    scroll_->setWidget(pages_);
    scroll_->viewport()->installEventFilter(this);
    layout->addWidget(scroll_, 1);

    connect(zoomIn_, &QToolButton::clicked, this, &PdfPreview::zoomIn);
    connect(zoomOut_, &QToolButton::clicked, this, &PdfPreview::zoomOut);
    connect(fit_, &QToolButton::clicked, this, &PdfPreview::fitToWidth);
    clear();
}

PdfPreview::~PdfPreview() { closeDocument(); }

// Документ читается из памяти, а не из файла. QPdfDocument, открыв файл
// сам, держит его до следующей загрузки: на Windows такой файл нельзя ни
// удалить, ни перезаписать — ни папку сеанса при выходе, ни PDF, который
// пользователь сохранил поверх. Ноты весят сотни килобайт, память не жалко.
void PdfPreview::closeDocument() {
    document_->close();
    buffer_->close();
    buffer_->setData(QByteArray());
}

bool PdfPreview::load(const QString& path) {
    closeDocument();
    path_ = path;
    QFile file(path);
    QPdfDocument::Error error = QPdfDocument::Error::FileNotFound;
    if (file.open(QIODevice::ReadOnly)) {
        buffer_->setData(file.readAll());
        file.close();
        buffer_->open(QIODevice::ReadOnly);
        // Устройство с произвольным доступом читается сразу, без ожидания.
        document_->load(buffer_);
        error = document_->error();
    }
    if (error != QPdfDocument::Error::None || document_->pageCount() == 0) {
        clear(tr("Could not open the PDF: %1").arg(path));
        return false;
    }
    message_->hide();
    for (QToolButton* button : {zoomIn_, zoomOut_, fit_}) button->setEnabled(true);
    fitWidth_ = true;
    fit_->setChecked(true);
    render();
    return true;
}

void PdfPreview::clear(const QString& message) {
    closeDocument();
    path_.clear();
    // Страницы — все виджеты макета, кроме сообщения.
    while (pagesLayout_->count() > 1) {
        QLayoutItem* item = pagesLayout_->takeAt(1);
        delete item->widget();
        delete item;
    }
    message_->setText(message.isEmpty() ? tr("The score will appear here.") : message);
    message_->show();
    pageInfo_->clear();
    for (QToolButton* button : {zoomIn_, zoomOut_, fit_}) button->setEnabled(false);
}

int PdfPreview::pageCount() const { return path_.isEmpty() ? 0 : document_->pageCount(); }

void PdfPreview::zoomIn() { setZoom(zoom_ * kStep); }

void PdfPreview::zoomOut() { setZoom(zoom_ / kStep); }

void PdfPreview::fitToWidth() {
    fitWidth_ = true;
    fit_->setChecked(true);
    render();
}

void PdfPreview::setZoom(double zoom) {
    if (pageCount() == 0) return;
    fitWidth_ = false;
    fit_->setChecked(false);
    zoom_ = qBound(kMinZoom, zoom, kMaxZoom);
    render();
}

double PdfPreview::fitZoom() const {
    if (pageCount() == 0) return 1.0;
    const QSizeF points = document_->pagePointSize(0);
    const int available = scroll_->viewport()->width() - 2 * kPageGap -
                          scroll_->verticalScrollBar()->sizeHint().width();
    const double pageWidth = points.width() / kPointsPerInch * kScreenDpi;
    return pageWidth > 0 ? qBound(kMinZoom, available / pageWidth, kMaxZoom) : 1.0;
}

void PdfPreview::render() {
    const int pages = pageCount();
    if (pages == 0) return;
    if (fitWidth_) zoom_ = fitZoom();
    const double ratio = devicePixelRatioF();
    while (pagesLayout_->count() > 1) {
        QLayoutItem* item = pagesLayout_->takeAt(1);
        delete item->widget();
        delete item;
    }
    for (int page = 0; page < pages; ++page) {
        const QSizeF points = document_->pagePointSize(page);
        const QSize logical = (points / kPointsPerInch * kScreenDpi * zoom_).toSize();
        QImage image = document_->render(page, logical * ratio);
        image.setDevicePixelRatio(ratio);
        auto* label = new QLabel(pages_);
        label->setPixmap(QPixmap::fromImage(image));
        label->setFixedSize(logical);
        label->setObjectName(QStringLiteral("previewPage"));
        label->setStyleSheet(QStringLiteral("background: white; border: 1px solid #c8c8c8;"));
        pagesLayout_->addWidget(label, 0, Qt::AlignHCenter);
    }
    pageInfo_->setText(tr("%n page(s), %1 %", nullptr, pages).arg(qRound(zoom_ * 100)));
}

void PdfPreview::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    if (fitWidth_ && pageCount() > 0) {
        const double fitted = fitZoom();
        if (qAbs(fitted - zoom_) > 0.01) render();
    }
}

bool PdfPreview::eventFilter(QObject* watched, QEvent* event) {
    if (watched == scroll_->viewport() && event->type() == QEvent::Wheel) {
        auto* wheel = static_cast<QWheelEvent*>(event);
        if (wheel->modifiers() & Qt::ControlModifier) {
            if (wheel->angleDelta().y() > 0) {
                zoomIn();
            } else if (wheel->angleDelta().y() < 0) {
                zoomOut();
            }
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}

}  // namespace mir
