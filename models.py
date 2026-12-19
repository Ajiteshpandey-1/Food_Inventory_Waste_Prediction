from sqlalchemy import Column, Date, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True)
    name = Column(String(80), nullable=False, unique=True)
    category = Column(String(40), nullable=False)
    shelf_life_days = Column(Integer, nullable=False)
    unit_cost = Column(Float, nullable=False)
    unit_price = Column(Float, nullable=False)


class DailyContext(Base):
    """External factors that are the same for every product on a given day."""
    __tablename__ = "daily_context"

    date = Column(Date, primary_key=True)
    temperature = Column(Float, nullable=False)


class Sale(Base):
    __tablename__ = "sales"
    __table_args__ = (Index("ix_sales_product_date", "product_id", "date"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, nullable=False)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    qty_sold = Column(Integer, nullable=False)
    promo = Column(Integer, nullable=False, default=0)


class Batch(Base):
    """One delivery of a product. Expiry is tracked per batch, not per product."""
    __tablename__ = "batches"
    __table_args__ = (Index("ix_batches_product_expiry", "product_id", "expiry_date"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    received_date = Column(Date, nullable=False)
    expiry_date = Column(Date, nullable=False)
    qty_received = Column(Integer, nullable=False)
    qty_remaining = Column(Integer, nullable=False)


class WasteLog(Base):
    __tablename__ = "waste_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, nullable=False)
    product_id = Column(Integer, ForeignKey("products.id"), nullable=False)
    batch_id = Column(Integer, ForeignKey("batches.id"))
    qty_wasted = Column(Integer, nullable=False)
    reason = Column(String(40), nullable=False, default="expired")
