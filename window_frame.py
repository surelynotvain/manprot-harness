"""Native controls over the desktop chat header. The compositor handles movement and resizing."""
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QRegion
from PySide6.QtWidgets import QApplication, QMenu, QToolButton, QWidget


class AppMenu(QMenu):
    """Native popup for title-bar commands and WebEngine's focused text editor."""

    def __init__(self, parent, light):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        background, ink, hover, muted = (('#E4E4E7', '#18181B', '#D4D4D8', '#71717A') if light else
                                         ('#26262B', '#F4F4F5', '#36363C', '#84848D'))
        self.setStyleSheet(f"""
            QMenu {{ background: {background}; color: {ink}; padding: 6px; border-radius: 14px; font-size: 13px; }}
            QMenu::item {{ padding: 8px 14px; min-width: 144px; border-radius: 9px; }}
            QMenu::item:selected {{ background: {hover}; }}
            QMenu::item:disabled {{ color: {muted}; }}
            QMenu::separator {{ height: 1px; background: {hover}; margin: 4px 8px; }}
        """)
        self.aboutToHide.connect(self.deleteLater)


class WindowButton(QToolButton):
    def __init__(self, parent, name, action):
        super().__init__(parent)
        self.setFixedSize(36, 36)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.label(name)
        self.clicked.connect(action)

    def label(self, name):
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.update()

    def paintEvent(self, event):
        name = self.accessibleName()
        light = self.parentWidget().light
        ink = QColor('#3F3F46' if light else '#BDBDC4')
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.underMouse() or self.hasFocus() or self.isDown():
            ink = QColor('#18181B' if light else '#F4F4F5')
            fill = QColor(ink)
            fill.setAlpha(32 if self.isDown() else 22)
            if name == 'Close' and (self.underMouse() or self.isDown()):
                ink, fill = QColor('#FFFFFF'), QColor('#DC2626')
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(self.rect(), 12, 12)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(ink, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.translate(18, 18)
        if name == 'Minimize':
            p.drawLine(-6, 0, 6, 0)
        elif name == 'Maximize':
            p.drawRoundedRect(QRectF(-5.5, -5.5, 11, 11), 1.5, 1.5)
        elif name == 'Restore':
            p.drawRoundedRect(QRectF(-6, -3, 9, 9), 1.2, 1.2)
            p.drawPolyline([QPointF(-3, -3), QPointF(-3, -6), QPointF(6, -6),
                            QPointF(6, 3), QPointF(3, 3)])
        else:
            p.drawLine(-5, -5, 5, 5)
            p.drawLine(-5, 5, 5, -5)


class WindowFrame(QWidget):
    """Only intercept the title, window buttons and outside six pixels of the window."""

    def __init__(self, window):
        super().__init__(window)
        self.light = False
        self.press = None
        self.holes = []
        self.setMouseTracking(True)
        self.minimize = WindowButton(self, 'Minimize', window.showMinimized)
        self.maximize = WindowButton(self, 'Maximize', self.toggle_maximized)
        self.exit_button = WindowButton(self, 'Close', window.close)
        window.installEventFilter(self)
        self.update_layout()

    def set_holes(self, boxes):
        """The page reports where its header buttons are: [[x, y, width, height], …]."""
        if isinstance(boxes, list) and all(isinstance(box, list) and len(box) == 4
                                           and all(type(n) is int and abs(n) < 100_000 for n in box) for box in boxes[:8]):
            self.holes = [QRect(*box) for box in boxes[:8]]
            self.update_layout()

    def set_light(self, light):
        self.light = light
        self.update()

    def eventFilter(self, obj, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.WindowStateChange):
            self.update_layout()
        return False

    def update_layout(self):
        window = self.window()
        self.setGeometry(window.rect())
        expanded = window.isMaximized() or window.isFullScreen()
        self.maximize.label('Restore' if expanded else 'Maximize')
        for i, button in enumerate((self.exit_button, self.maximize, self.minimize)):
            button.move(self.width() - 48 - i * 38, 16)
        # Match the 12px inset and 44px header in app.css. The page's own buttons there stay clickable.
        area = QRegion(QRect(0, 0, self.width(), 56))
        for hole in self.holes:
            area -= QRegion(hole)
        self.border = 0 if expanded else 6
        if self.border:
            b = self.border
            area |= QRegion(self.rect()) - QRegion(self.rect().adjusted(b, b, -b, -b))
        self.setMask(area)
        self.unsetCursor()

    def toggle_maximized(self):
        window = self.window()
        if window.isMaximized() or window.isFullScreen():
            window.showNormal()
        else:
            window.showMaximized()

    def contextMenuEvent(self, event):
        self.press = None
        menu = AppMenu(self, self.light)
        for button in (self.minimize, self.maximize, self.exit_button):
            if button is self.exit_button:
                menu.addSeparator()
            menu.addAction(button.accessibleName(), button.click)
        menu.popup(event.globalPos())
        event.accept()

    def edges(self, pos):
        edge = Qt.Edge(0)
        if not self.border:
            return edge
        if pos.x() < self.border:
            edge |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - self.border:
            edge |= Qt.Edge.RightEdge
        if pos.y() < self.border:
            edge |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - self.border:
            edge |= Qt.Edge.BottomEdge
        return edge

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press = None
            edges = self.edges(event.position())
            if edges:
                self.window().windowHandle().startSystemResize(edges)
            else:
                self.press = event.globalPosition()

    def mouseMoveEvent(self, event):
        if self.press is not None and event.buttons() & Qt.MouseButton.LeftButton:
            if (event.globalPosition() - self.press).manhattanLength() >= QApplication.startDragDistance():
                self.press = None
                self.window().windowHandle().startSystemMove()
            return
        edge = self.edges(event.position())
        if not edge:
            self.unsetCursor()
        elif edge in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edge in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        elif edge in (Qt.Edge.LeftEdge | Qt.Edge.TopEdge, Qt.Edge.RightEdge | Qt.Edge.BottomEdge):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)

    def mouseReleaseEvent(self, event):
        self.press = None

    def mouseDoubleClickEvent(self, event):
        self.press = None
        if event.button() == Qt.MouseButton.LeftButton and not self.edges(event.position()):
            self.toggle_maximized()
