/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.execution.window

import java.lang.management.ManagementFactory
import java.time.Duration

import scala.collection.mutable.ArrayBuffer

import com.sun.management.UnixOperatingSystemMXBean

import org.apache.spark.{LocalSparkContext, SparkConf, SparkContext, SparkException, SparkFunSuite}
import org.apache.spark.internal.config.UNSAFE_SORTER_SPILL_READ_AHEAD_ENABLED
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, Expression, GapFillNeighbors, GenericInternalRow, InterpolateBFill, InterpolateFFill, InterpolateFunction, InterpolateLinear, Lag, Literal, MutableProjection, NamedExpression, NthValue, OffsetWindowFunction, SortOrder, SpecificInternalRow, UnsafeProjection, UnsafeRow}
import org.apache.spark.sql.catalyst.plans.logical.GapFillMethod
import org.apache.spark.sql.execution.ExternalAppendOnlyUnsafeRowArray
import org.apache.spark.sql.execution.metric.SQLMetric
import org.apache.spark.sql.types.{DataType, DateType, IntegerType, TimestampNTZType}

/**
 * Tests for the window partition-size guard. Most frames track the per-row index and window
 * bounds in 32-bit `Int`s, so a partition larger than `Int.MaxValue` rows is rejected with a clear
 * error instead of silently producing wrong results, unless every frame declares
 * `supportsLargePartition` (LEAD/LAG and unbounded NTH_VALUE). See
 * `WindowEvaluatorFactoryBase.checkPartitionSizeLimit`.
 *
 * All frames here are real frames, so the tests read each frame's actual
 * `supportsLargePartition` rather than a value a stub was told to return.
 */
class WindowFunctionFrameSuite extends SparkFunSuite with LocalSparkContext {
  import WindowFunctionFrameSuite._

  /** Minimal factory exposing the protected partition-size guard for testing. */
  private class TestFactory extends WindowEvaluatorFactoryBase {
    override def windowExpression: Seq[NamedExpression] = Nil
    override def partitionSpec: Seq[Expression] = Nil
    override def orderSpec: Seq[SortOrder] = Nil
    override def childOutput: Seq[Attribute] = Nil
    override def spillSize: SQLMetric = null

    def check(numRows: Long, frames: WindowFunctionFrame*): Unit =
      checkPartitionSizeLimit(numRows, frames.toArray)
  }

  private val maxRows = Int.MaxValue.toLong
  private val attr = AttributeReference("v", IntegerType, nullable = true)()
  private val newProjection =
    (expressions: Seq[Expression], schema: Seq[Attribute]) =>
      MutableProjection.create(expressions, schema)

  private def target = new SpecificInternalRow(Seq(IntegerType))

  /** LAG(v, 1): a frameless offset frame. */
  private def lagFrame: WindowFunctionFrame =
    new FrameLessOffsetWindowFunctionFrame(
      target,
      ordinal = 0,
      Array[OffsetWindowFunction](Lag(attr, Literal(1), Literal(null, IntegerType), false)),
      Seq[Attribute](attr),
      newProjection,
      offset = -1)

  /** NTH_VALUE(v, 1) over the whole partition. */
  private def unboundedNthValueFrame: WindowFunctionFrame =
    new UnboundedOffsetWindowFunctionFrame(
      target,
      ordinal = 0,
      Array[OffsetWindowFunction](NthValue(attr, Literal(1), ignoreNulls = false)),
      Seq[Attribute](attr),
      newProjection,
      offset = 1)

  /** NTH_VALUE(v, 1) over UNBOUNDED PRECEDING AND CURRENT ROW; its `write` reads the row index. */
  private def unboundedPrecedingNthValueFrame: WindowFunctionFrame =
    new UnboundedPrecedingOffsetWindowFunctionFrame(
      target,
      ordinal = 0,
      Array[OffsetWindowFunction](NthValue(attr, Literal(1), ignoreNulls = false)),
      Seq[Attribute](attr),
      newProjection,
      offset = 1)

  /** An aggregate over the whole partition; inherits the default `supportsLargePartition`. */
  private def unboundedAggregateFrame: WindowFunctionFrame =
    new UnboundedWindowFunctionFrame(target, processor = null)

  test("frames declare whether they support partitions larger than Int.MaxValue rows") {
    assert(lagFrame.supportsLargePartition)
    assert(unboundedNthValueFrame.supportsLargePartition)
    assert(!unboundedPrecedingNthValueFrame.supportsLargePartition)
    // Fails if the `WindowFunctionFrame` default ever becomes `true`.
    assert(!unboundedAggregateFrame.supportsLargePartition)
  }

  test("partitions up to Int.MaxValue rows are allowed for every frame") {
    val factory = new TestFactory
    factory.check(0L, unboundedAggregateFrame)
    factory.check(maxRows, unboundedAggregateFrame, unboundedPrecedingNthValueFrame)
  }

  test("larger partitions are allowed when every frame supports them") {
    val factory = new TestFactory
    factory.check(maxRows + 1, lagFrame)
    factory.check(Long.MaxValue, lagFrame, unboundedNthValueFrame)
  }

  test("larger partitions are rejected with a clear error if any frame does not support them") {
    val factory = new TestFactory
    val e = intercept[SparkException] {
      factory.check(maxRows + 1, unboundedAggregateFrame)
    }
    assert(e.getCondition == "WINDOW_FUNCTION_PARTITION_SIZE_EXCEEDS_LIMIT")
    assert(e.getMessageParameters.get("numRows") == (maxRows + 1).toString)

    // A single unsupported frame alongside supported ones is enough to reject.
    intercept[SparkException] {
      factory.check(maxRows + 1, lagFrame, unboundedPrecedingNthValueFrame)
    }
  }

  /** A LAG(v, 1) frame whose cursor a test can move, to reach positions it cannot iterate to. */
  private class SeekableLagFrame(result: SpecificInternalRow)
    extends FrameLessOffsetWindowFunctionFrame(
      result,
      ordinal = 0,
      Array[OffsetWindowFunction](Lag(attr, Literal(1), Literal(null, IntegerType), false)),
      Seq[Attribute](attr),
      newProjection,
      offset = -1) {

    def startCursorAt(index: Int): Unit = {
      inputIndex = index
    }
  }

  test("LAG keeps returning real rows when its cursor crosses Int.MaxValue") {
    // `OffsetWindowFunctionFrameBase.inputIndex` is a `Long`. As an `Int` it would wrap negative
    // after Int.MaxValue rows, `inputIndex >= 0` would turn false, and every later row would
    // silently get the default value (NULL) instead of the lagged value. A partition that large
    // cannot be built in a unit test, so use a small array that reports a length above
    // Int.MaxValue and start the cursor just below the boundary.
    val values = Seq(10, 20, 30, 40, 50)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](IntegerType))
    val rows = new ExternalAppendOnlyUnsafeRowArray(
      null, null, null, null, 1024, 1L, 100, Long.MaxValue, 100, Long.MaxValue) {
      override def length: Long = maxRows + 10
    }
    values.foreach(v => rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](v)))))

    val result = target
    val frame = new SeekableLagFrame(result)
    frame.prepare(rows)
    frame.startCursorAt(Int.MaxValue - 1)

    // The cursor is at Int.MaxValue - 1, Int.MaxValue, Int.MaxValue + 1 and Int.MaxValue + 2 for
    // these four writes; the last two are past the boundary.
    values.take(4).zipWithIndex.foreach { case (expected, i) =>
      frame.write(i, InternalRow.empty)
      assert(!result.isNullAt(0), s"write $i returned the default value")
      assert(result.getInt(0) == expected, s"write $i")
    }
  }

  test("an INTERPOLATE frame writes its results from its position in the result row") {
    val v = AttributeReference("v", IntegerType)()
    val t = AttributeReference("t", IntegerType)()
    val rows = new ExternalAppendOnlyUnsafeRowArray(
      null, null, null, null, 1024, 1L, 100, Long.MaxValue, 100, Long.MaxValue)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](IntegerType, IntegerType))
    val values = Seq[Integer](null, 10, null, 30, null)
    values.zipWithIndex.foreach { case (value, i) =>
      rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](value, i))))
    }
    // The first position belongs to another frame of the same window.
    val result = new SpecificInternalRow(Seq(IntegerType, IntegerType, IntegerType))
    val frame = new InterpolateWindowFunctionFrame(result, 1,
      Array[InterpolateFunction](InterpolateFFill(v, Seq(t)), InterpolateBFill(v, Seq(t))),
      Seq(v, t), newProjection)
    frame.prepare(rows)
    val fills = (0 until rows.length.toInt).map { i =>
      result.setInt(0, -1)
      frame.write(i, toUnsafeRow(new GenericInternalRow(Array[Any](values(i), i))))
      assert(result.getInt(0) == -1, s"row $i")
      (Option(result.get(1, IntegerType)), Option(result.get(2, IntegerType)))
    }
    assert(fills == Seq((None, Some(10)), (Some(10), Some(10)), (Some(10), Some(30)),
      (Some(30), Some(30)), (Some(30), None)))
  }

  test("an INTERPOLATE frame keeps the fill state of each function apart") {
    val a = AttributeReference("a", IntegerType)()
    val b = AttributeReference("b", IntegerType)()
    val t = AttributeReference("t", IntegerType)()
    val rows = new ExternalAppendOnlyUnsafeRowArray(
      null, null, null, null, 1024, 1L, 100, Long.MaxValue, 100, Long.MaxValue)
    val toUnsafeRow =
      UnsafeProjection.create(Array[DataType](IntegerType, IntegerType, IntegerType))
    // a and b have their NULL values on different rows, and their next values on other rows.
    val values = Seq[(Integer, Integer)](
      (null, 2), (1, null), (null, 3), (null, null), (5, null), (null, 6))
    values.zipWithIndex.foreach { case ((x, y), i) =>
      rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](x, y, i))))
    }
    val result = new SpecificInternalRow(Seq.fill(4)(IntegerType))
    val frame = new InterpolateWindowFunctionFrame(result, 0, Array[InterpolateFunction](
      InterpolateFFill(a, Seq(t)), InterpolateBFill(a, Seq(t)),
      InterpolateFFill(b, Seq(t)), InterpolateBFill(b, Seq(t))), Seq(a, b, t), newProjection)
    frame.prepare(rows)
    val iterator = rows.generateIterator()
    val fills = values.indices.map { i =>
      frame.write(i, iterator.next())
      (0 until 4).map(f => Option(result.get(f, IntegerType)))
    }
    // FFILL and BFILL of a, then FFILL and BFILL of b.
    assert(fills == Seq(
      Seq(None, Some(1), Some(2), Some(2)),
      Seq(Some(1), Some(1), Some(2), Some(3)),
      Seq(Some(1), Some(5), Some(3), Some(3)),
      Seq(Some(1), Some(5), Some(3), Some(6)),
      Seq(Some(5), Some(5), Some(3), Some(6)),
      Seq(Some(5), None, Some(6), Some(6))))
  }

  test("a LINEAR fill between two sources that share its ORDER BY value takes one of them") {
    val v = AttributeReference("v", IntegerType)()
    val day = AttributeReference("day", DateType)()
    val rows = new ExternalAppendOnlyUnsafeRowArray(
      null, null, null, null, 1024, 1L, 100, Long.MaxValue, 100, Long.MaxValue)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](IntegerType, DateType))
    // A SQL query cannot fix the order of rows that share an ORDER BY value, so the rows come in
    // this order here. The NULL value on day 5 sits between the sources 20 and 40 of day 5.
    val input = Seq[(Integer, Int)]((10, 0), (20, 5), (null, 5), (40, 5), (null, 9))
    input.foreach { case (value, days) =>
      rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](value, days))))
    }
    val result = new SpecificInternalRow(Seq(IntegerType))
    val frame = new InterpolateWindowFunctionFrame(result, 0,
      Array[InterpolateFunction](InterpolateLinear(v, Seq(day))), Seq(v, day), newProjection)
    frame.prepare(rows)
    val iterator = rows.generateIterator()
    val fills = input.indices.map { i =>
      frame.write(i, iterator.next())
      Option(result.get(0, IntegerType))
    }
    assert(fills.take(2) == Seq(Some(10), Some(20)), fills)
    assert(Set[Option[Any]](Some(20), Some(40)).contains(fills(2)), fills)
    // The last NULL value has no source after it.
    assert(fills.drop(3) == Seq(Some(40), None), fills)
  }

  test("an INTERPOLATE frame closes its spill readers when the last row is written") {
    assume(openFileCount().isDefined, "needs a JVM that counts its open files")
    // Without read-ahead, each spill reader holds one open file and no extra thread.
    sc = new SparkContext("local", "WindowFunctionFrameSuite",
      new SparkConf(false).set(UNSAFE_SORTER_SPILL_READ_AHEAD_ENABLED, false))
    // One task, since a task closes the spill readers that are still open only when it ends.
    val openedFiles = sc.parallelize(Seq(0), 1)
      .mapPartitions(_ => Iterator.single(bfillWithoutNextPartition()))
      .collect().head
    // The partition spills into about 20 files, and the BFILL scan stops in the first one. The
    // frame must release its readers after the last row, before any next partition is prepared.
    assert(openedFiles < 5, s"the frame left $openedFiles more files open")
  }

  test("an INTERPOLATE frame closes the spill readers of a partition it leaves early") {
    assume(openFileCount().isDefined, "needs a JVM that counts its open files")
    // Without read-ahead, each spill reader holds one open file and no extra thread.
    sc = new SparkContext("local", "WindowFunctionFrameSuite",
      new SparkConf(false).set(UNSAFE_SORTER_SPILL_READ_AHEAD_ENABLED, false))
    // One task, since a task closes the spill readers that are still open only when it ends.
    val (fills, openedFiles) = sc.parallelize(Seq(0), 1)
      .mapPartitions(_ => Iterator.single(spilledBFill()))
      .collect().head
    // The only NULL value of each partition, in its first row, gets the value of the second row.
    assert(fills.forall(_ == (1 +: (1 until spilledRows))))
    // Each partition spills into several files, and the BFILL scan stops in the first one. Readers
    // left open would keep those files open until the task ended.
    assert(openedFiles < spilledPartitions, s"the frame left $openedFiles more files open")
  }

  test("a GAP FILL frame closes its spill readers when the last row is written") {
    assume(openFileCount().isDefined, "needs a JVM that counts its open files")
    // Without read-ahead, each spill reader holds one open file and no extra thread.
    sc = new SparkContext("local", "WindowFunctionFrameSuite",
      new SparkConf(false).set(UNSAFE_SORTER_SPILL_READ_AHEAD_ENABLED, false))
    // One task, since a task closes the spill readers that are still open only when it ends.
    val openedFiles = sc.parallelize(Seq(0), 1)
      .mapPartitions(_ => Iterator.single(gapFillBFillWithoutNextPartition()))
      .collect().head
    // The partition spills into about 20 files, and the BFILL scan stops in the first one. The
    // frame must release its readers after the last row, before any next partition is prepared.
    assert(openedFiles < 5, s"the frame left $openedFiles more files open")
  }

  test("a GAP FILL frame closes the spill readers of a partition it leaves early") {
    assume(openFileCount().isDefined, "needs a JVM that counts its open files")
    // Without read-ahead, each spill reader holds one open file and no extra thread.
    sc = new SparkContext("local", "WindowFunctionFrameSuite",
      new SparkConf(false).set(UNSAFE_SORTER_SPILL_READ_AHEAD_ENABLED, false))
    // One task, since a task closes the spill readers that are still open only when it ends.
    val (fills, openedFiles) = sc.parallelize(Seq(0), 1)
      .mapPartitions(_ => Iterator.single(spilledGapFillBFill()))
      .collect().head
    // The gap after the first row of each partition is filled from the second row.
    assert(fills.forall(_ == 1))
    // Each partition spills into several files, and the BFILL scan stops in the first one. Readers
    // left open would keep those files open until the task ended.
    assert(openedFiles < spilledPartitions, s"the frame left $openedFiles more files open")
  }

  test("a GAP FILL frame starts its BFILL and LINEAR scans after the row that needs them") {
    sc = new SparkContext("local", "WindowFunctionFrameSuite", new SparkConf(false))
    val (fills, starts) = sc.parallelize(Seq(0), 1)
      .mapPartitions(_ => Iterator.single(gapFillLateGap()))
      .collect().head
    // Only row 150 is followed by a gap. Both columns are NULL in rows 151 to 154, so both scans
    // find row 155. The fields are the BFILL value, then the last value and time and the next
    // value and time of LINEAR.
    assert(fills(150) == Seq(155, 150, 150 * minute, 155, 164 * minute))
    assert(fills.zipWithIndex.forall { case (row, i) => i == 150 || row.forall(_ == null) })
    // Each scan starts at the row after row 150, not at the first row of the partition.
    assert(starts == Seq(151, 151))
  }
}

object WindowFunctionFrameSuite {
  val spilledPartitions = 20
  val spilledRows = 50
  val minute: Long = Duration.ofMinutes(1).toNanos / 1000

  def openFileCount(): Option[Long] = ManagementFactory.getOperatingSystemMXBean match {
    case unix: UnixOperatingSystemMXBean => Some(unix.getOpenFileDescriptorCount)
    case _ => None
  }

  /**
   * Fills `spilledPartitions` partitions of `spilledRows` rows with an INTERPOLATE_BFILL frame,
   * in one buffer that spills every 10 rows. Only the first row of each partition has a NULL
   * value. Returns the result of each partition, and how many more files the JVM has open after
   * the frame moved past the last partition than before the first one, while the task still runs.
   */
  def spilledBFill(): (Seq[Seq[Int]], Long) = {
    val v = AttributeReference("v", IntegerType)()
    val t = AttributeReference("t", IntegerType)()
    val result = new SpecificInternalRow(Seq(IntegerType))
    val frame = new InterpolateWindowFunctionFrame(result, 0,
      Array[InterpolateFunction](InterpolateBFill(v, Seq(t))), Seq(v, t),
      (expressions, schema) => MutableProjection.create(expressions, schema))
    val rows = new ExternalAppendOnlyUnsafeRowArray(1, Long.MaxValue, 10, Long.MaxValue)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](IntegerType, IntegerType))
    val before = openFileCount().get
    try {
      val fills = (0 until spilledPartitions).map { _ =>
        rows.clear()
        val spilledBefore = rows.spillSize
        (0 until spilledRows).foreach { i =>
          val value = if (i == 0) null else Integer.valueOf(i)
          rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](value, i))))
        }
        // The test needs spill readers, so every partition must write to disk.
        assert(rows.spillSize > spilledBefore, "a partition did not spill")
        frame.prepare(rows)
        val iterator = rows.generateIterator()
        (0 until spilledRows).map { i =>
          frame.write(i, iterator.next())
          result.getInt(0)
        }
      }
      // Move the frame past the last partition, as the window operator does for the next one.
      rows.clear()
      frame.prepare(rows)
      (fills, openFileCount().get - before)
    } finally {
      rows.clear()
    }
  }

  /**
   * Fills one partition of 200 rows with an INTERPOLATE_BFILL frame, in a buffer that spills
   * every 10 rows. Only the first row has a NULL value. Returns how many more files the JVM has
   * open after the last row is written than before the partition was buffered, while the task
   * still runs and before any next partition is prepared.
   */
  def bfillWithoutNextPartition(): Long = {
    val v = AttributeReference("v", IntegerType)()
    val t = AttributeReference("t", IntegerType)()
    val result = new SpecificInternalRow(Seq(IntegerType))
    val frame = new InterpolateWindowFunctionFrame(result, 0,
      Array[InterpolateFunction](InterpolateBFill(v, Seq(t))), Seq(v, t),
      (expressions, schema) => MutableProjection.create(expressions, schema))
    val rows = new ExternalAppendOnlyUnsafeRowArray(1, Long.MaxValue, 10, Long.MaxValue)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](IntegerType, IntegerType))
    val numRows = 200
    val before = openFileCount().get
    try {
      (0 until numRows).foreach { i =>
        val value = if (i == 0) null else Integer.valueOf(i)
        rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](value, i))))
      }
      assert(rows.spillSize > 0, "the partition did not spill")
      frame.prepare(rows)
      val iterator = rows.generateIterator()
      (0 until numRows).foreach { i =>
        frame.write(i, iterator.next())
        assert(result.getInt(0) == (if (i == 0) 1 else i), s"row $i")
      }
      openFileCount().get - before
    } finally {
      rows.clear()
    }
  }

  /**
   * Computes the GAP FILL window function of `spilledPartitions` partitions of `spilledRows` rows
   * with one BFILL column, in one buffer that spills every 10 rows. Only the first row of each
   * partition is followed by a gap, so the BFILL scan stops at the second row. Returns the BFILL
   * value of the first row of each partition, and how many more files the JVM has open after the
   * frame moved past the last partition than before the first one, while the task still runs.
   */
  def spilledGapFillBFill(): (Seq[Int], Long) = {
    val t = AttributeReference("t", TimestampNTZType)()
    val v = AttributeReference("v", IntegerType)()
    val function = GapFillNeighbors(t, Seq(v), Seq(GapFillMethod.BackwardFill),
      binWidth = Literal(Duration.ofMinutes(1)), alignTo = Literal(0L, TimestampNTZType),
      rangeStart = None, rangeEnd = None, maxGap = None, timeZoneId = None)
    val result = new SpecificInternalRow(Seq(function.dataType))
    val frame = new GapFillNeighborsWindowFunctionFrame(result, 0, Array(function), Seq(t, v),
      (expressions, schema) => MutableProjection.create(expressions, schema))
    val rows = new ExternalAppendOnlyUnsafeRowArray(1, Long.MaxValue, 10, Long.MaxValue)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](TimestampNTZType, IntegerType))
    val before = openFileCount().get
    try {
      val fills = (0 until spilledPartitions).map { _ =>
        rows.clear()
        (0 until spilledRows).foreach { i =>
          // A gap of 10 minutes after the first row, then one row each minute.
          val time = if (i == 0) 0L else (9 + i) * minute
          rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](time, i))))
        }
        frame.prepare(rows)
        val iterator = rows.generateIterator()
        (0 until spilledRows).map { i =>
          frame.write(i, iterator.next())
          // The struct holds the time of the next row, whether the row is the first one, and
          // the BFILL value.
          val struct = result.getStruct(0, function.dataType.length)
          val bfill = GapFillNeighbors.firstValueFields(function.fillMethods).head
          if (struct.isNullAt(bfill)) -1 else struct.getInt(bfill)
        }.head
      }
      // Move the frame past the last partition, as the window operator does for the next one.
      rows.clear()
      frame.prepare(rows)
      (fills, openFileCount().get - before)
    } finally {
      rows.clear()
    }
  }

  /**
   * Computes the GAP FILL window function of one partition of 200 rows with one BFILL column, in
   * a buffer that spills every 10 rows. Only the first row is followed by a gap. Returns how many
   * more files the JVM has open after the last row is written than before the partition was
   * buffered, while the task still runs and before any next partition is prepared.
   */
  def gapFillBFillWithoutNextPartition(): Long = {
    val t = AttributeReference("t", TimestampNTZType)()
    val v = AttributeReference("v", IntegerType)()
    val function = GapFillNeighbors(t, Seq(v), Seq(GapFillMethod.BackwardFill),
      binWidth = Literal(Duration.ofMinutes(1)), alignTo = Literal(0L, TimestampNTZType),
      rangeStart = None, rangeEnd = None, maxGap = None, timeZoneId = None)
    val result = new SpecificInternalRow(Seq(function.dataType))
    val frame = new GapFillNeighborsWindowFunctionFrame(result, 0, Array(function), Seq(t, v),
      (expressions, schema) => MutableProjection.create(expressions, schema))
    val rows = new ExternalAppendOnlyUnsafeRowArray(1, Long.MaxValue, 10, Long.MaxValue)
    val toUnsafeRow = UnsafeProjection.create(Array[DataType](TimestampNTZType, IntegerType))
    val numRows = 200
    val before = openFileCount().get
    try {
      (0 until numRows).foreach { i =>
        // A gap of 10 minutes after the first row, then one row each minute.
        val time = if (i == 0) 0L else (9 + i) * minute
        rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](time, i))))
      }
      assert(rows.spillSize > 0, "the partition did not spill")
      frame.prepare(rows)
      val iterator = rows.generateIterator()
      (0 until numRows).foreach { i =>
        frame.write(i, iterator.next())
        if (i == 0) {
          // The struct holds the time of the next row, whether the row is the first one, and
          // the BFILL value, which is the value of the second row.
          val bfill = GapFillNeighbors.firstValueFields(function.fillMethods).head
          assert(result.getStruct(0, function.dataType.length).getInt(bfill) == 1)
        }
      }
      openFileCount().get - before
    } finally {
      rows.clear()
    }
  }

  /**
   * Computes the GAP FILL window function of one partition of 200 rows with one BFILL and one
   * LINEAR column, in a buffer that spills every 10 rows. Only row 150 is followed by a gap, and
   * both columns are NULL in rows 151 to 154. Returns the BFILL and LINEAR fields of each row, and
   * the start row of each iterator that the frame creates after it is prepared.
   */
  def gapFillLateGap(): (Seq[Seq[Any]], Seq[Int]) = {
    val t = AttributeReference("t", TimestampNTZType)()
    val v = AttributeReference("v", IntegerType)()
    val w = AttributeReference("w", IntegerType)()
    val function = GapFillNeighbors(t, Seq(v, w),
      Seq(GapFillMethod.BackwardFill, GapFillMethod.Linear),
      binWidth = Literal(Duration.ofMinutes(1)), alignTo = Literal(0L, TimestampNTZType),
      rangeStart = None, rangeEnd = None, maxGap = None, timeZoneId = None)
    val result = new SpecificInternalRow(Seq(function.dataType))
    val frame = new GapFillNeighborsWindowFunctionFrame(result, 0, Array(function), Seq(t, v, w),
      (expressions, schema) => MutableProjection.create(expressions, schema))
    val starts = ArrayBuffer[Int]()
    // A real buffer that also records the start row of each iterator, which the result alone does
    // not show.
    val rows = new ExternalAppendOnlyUnsafeRowArray(1, Long.MaxValue, 10, Long.MaxValue) {
      override def generateIterator(startIndex: Int): Iterator[UnsafeRow] = {
        starts += startIndex
        super.generateIterator(startIndex)
      }
    }
    val toUnsafeRow =
      UnsafeProjection.create(Array[DataType](TimestampNTZType, IntegerType, IntegerType))
    val numRows = 200
    try {
      (0 until numRows).foreach { i =>
        // One row each minute, with a gap of 10 minutes after row 150.
        val time = (if (i <= 150) i else i + 9) * minute
        val value = if (i > 150 && i < 155) null else Integer.valueOf(i)
        rows.add(toUnsafeRow(new GenericInternalRow(Array[Any](time, value, value))))
      }
      assert(rows.spillSize > 0, "the partition did not spill")
      val iterator = rows.generateIterator()
      frame.prepare(rows)
      starts.clear()
      // The struct starts with the time of the next row and whether the row is the first one, and
      // the value fields of both columns follow up to the end of the struct.
      val firstValueField = GapFillNeighbors.firstValueFields(function.fillMethods).head
      val fills = (0 until numRows).map { i =>
        frame.write(i, iterator.next())
        val struct = result.getStruct(0, function.dataType.length)
        (firstValueField until function.dataType.length).map { field =>
          if (struct.isNullAt(field)) null else struct.get(field, function.dataType(field).dataType)
        }
      }
      (fills, starts.toSeq)
    } finally {
      rows.clear()
    }
  }
}
