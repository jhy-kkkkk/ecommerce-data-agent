from decimal import Decimal

"""电商核心表：商品"""
from app.database import Base
from sqlalchemy import String, Numeric, Text
from sqlalchemy.orm import Mapped, mapped_column


class Product(Base):
    """商品表
    review_status 仅表示是否待人工复核，与上下架无关。
    Agent 允许在人工确认后把商品标为 pending_review，
    禁止修改 shelf_status（上下架）。
    """

    __tablename__ = "products"
    __table_args__ = {"comment": "商品表"}

    name: Mapped[str] = mapped_column(String(100), nullable=False, comment="商品名称")
    category: Mapped[str] = mapped_column(
        String(50), nullable=False, comment="商品类目"
    )
    description: Mapped[str] = mapped_column(Text, nullable=False, comment="商品描述")
    price: Mapped[Decimal] = mapped_column(
        Numeric(10, 2), nullable=False, comment="商品价格"
    )
    stock: Mapped[int] = mapped_column(
        nullable=False, default=0, comment="商品库存数量"
    )
    # on_sale=在售，off_shelf=下架（Agent 禁止修改）
    shelf_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="on_sale", comment="商品上下架状态"
    )
    # normal=正常，pending_review=待人工复核（Agent 可在确认后写入）
    review_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", comment="人工复核状态"
    )
