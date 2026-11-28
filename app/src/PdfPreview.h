#pragma once

// Предпросмотр нот в окне (#43, F-33).
//
// Страницы PDF рендерятся в изображения (QtPdf — тот же движок PDFium,
// что в браузере Chrome) и листаются в прокручиваемой области. Масштаб —
// кнопками, Ctrl+колесо или «по ширине»: после правки настроек ноты видны
// сразу, без внешней программы.

#include <QImage>
#include <QWidget>

class QBuffer;
class QLabel;
class QPdfDocument;
class QScrollArea;
class QToolButton;
class QVBoxLayout;

namespace mir {

class PdfPreview : public QWidget {
    Q_OBJECT
public:
    explicit PdfPreview(QWidget* parent = nullptr);
    ~PdfPreview() override;

    // Открыть файл. false — не открылся, показано сообщение.
    bool load(const QString& path);
    // Убрать страницы и показать сообщение.
    void clear(const QString& message = QString());

    int pageCount() const;
    double zoom() const { return zoom_; }
    bool fitsWidth() const { return fitWidth_; }
    QString path() const { return path_; }

public slots:
    void zoomIn();
    void zoomOut();
    void fitToWidth();

protected:
    void resizeEvent(QResizeEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void setZoom(double zoom);
    void render();
    double fitZoom() const;

    void closeDocument();

    QPdfDocument* document_;
    QBuffer* buffer_;  // PDF целиком в памяти: файл на диске не держится открытым
    QScrollArea* scroll_;
    QWidget* pages_;
    QVBoxLayout* pagesLayout_;
    QLabel* message_;
    QLabel* pageInfo_;
    QToolButton* zoomOut_;
    QToolButton* zoomIn_;
    QToolButton* fit_;
    QString path_;
    double zoom_ = 1.0;  // 1 — 96 точек на дюйм
    bool fitWidth_ = true;
};

}  // namespace mir
