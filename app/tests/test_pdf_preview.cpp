// Предпросмотр PDF (#43): страницы, масштаб, освобождение файла.

#include "PdfPreview.h"

#include <QFile>
#include <QLabel>
#include <QPainter>
#include <QPdfWriter>
#include <QTemporaryDir>
#include <QtTest>

using mir::PdfPreview;

namespace {

QString makePdf(const QString& path, int pages) {
    QPdfWriter writer(path);
    writer.setPageSize(QPageSize(QPageSize::A4));
    QPainter painter(&writer);
    for (int page = 0; page < pages; ++page) {
        if (page > 0) writer.newPage();
        painter.drawText(QPointF(500, 500), QStringLiteral("Страница %1").arg(page + 1));
    }
    painter.end();
    return path;
}

int shownPages(const PdfPreview& preview) {
    return int(preview.findChildren<QLabel*>(QStringLiteral("previewPage")).size());
}

}  // namespace

class TestPdfPreview : public QObject {
    Q_OBJECT
private slots:
    void showsAllPages() {
        QTemporaryDir dir;
        const QString pdf = makePdf(dir.filePath(QStringLiteral("ноты.pdf")), 3);
        PdfPreview preview;
        preview.resize(800, 600);
        preview.show();
        QVERIFY(preview.load(pdf));
        QCOMPARE(preview.pageCount(), 3);
        QCOMPARE(shownPages(preview), 3);
        QVERIFY(preview.fitsWidth());
    }

    void zoomChangesThePageSize() {
        QTemporaryDir dir;
        PdfPreview preview;
        preview.resize(800, 600);
        preview.show();
        QVERIFY(preview.load(makePdf(dir.filePath(QStringLiteral("a.pdf")), 1)));
        const auto width = [&preview]() {
            return preview.findChild<QLabel*>(QStringLiteral("previewPage"))->width();
        };
        const int fitted = width();
        preview.zoomIn();
        QVERIFY(!preview.fitsWidth());
        QVERIFY(width() > fitted);
        preview.zoomOut();
        preview.zoomOut();
        QVERIFY(width() < fitted);
        preview.fitToWidth();
        QCOMPARE(width(), fitted);
    }

    void brokenFileShowsAMessage() {
        QTemporaryDir dir;
        const QString path = dir.filePath(QStringLiteral("broken.pdf"));
        QFile file(path);
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write("not a pdf");
        file.close();
        PdfPreview preview;
        QVERIFY(!preview.load(path));
        QCOMPARE(preview.pageCount(), 0);
        QVERIFY(preview.findChild<QLabel*>(QStringLiteral("previewMessage"))->isVisibleTo(&preview));
    }

    void fileIsNotHeldOpen() {
        // На Windows открытый файл нельзя ни удалить, ни перезаписать: ни
        // папку сеанса при выходе, ни PDF, сохранённый поверх показанного.
        QTemporaryDir dir;
        const QString pdf = makePdf(dir.filePath(QStringLiteral("b.pdf")), 2);
        PdfPreview preview;
        preview.resize(800, 600);
        QVERIFY(preview.load(pdf));
        QVERIFY(QFile::remove(pdf));  // страницы показаны, файл свободен
        preview.zoomIn();             // и перерисовка идёт из памяти
        QCOMPARE(shownPages(preview), 2);
        preview.clear();
        QCOMPARE(preview.pageCount(), 0);
        QCOMPARE(shownPages(preview), 0);
    }

    void missingFileShowsAMessage() {
        PdfPreview preview;
        QVERIFY(!preview.load(QStringLiteral("/нет/такого/файла.pdf")));
        QCOMPARE(preview.pageCount(), 0);
    }
};

QTEST_MAIN(TestPdfPreview)
#include "test_pdf_preview.moc"
