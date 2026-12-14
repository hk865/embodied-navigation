/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#include "liv_mapper_internal.hpp"

void LIVMapper::checkBufferCapacity(const char *queue, size_t count, size_t limit) {
    if (limit && count >= limit) {
        pending_pair.retire(PendingLivoPair::Aborted);
        throw std::runtime_error(std::string("sensor cache capacity: ") + queue +
            " count=" + std::to_string(count) + " limit=" + std::to_string(limit) +
            "; refusing new sample, new owned run required");
    }
}

bool LIVMapper::pendingImageMatches() const {
    return !img_buffer.empty() && !img_buffer.front().empty() &&
        img_buffer.size() == img_time_buffer.size() &&
        img_time_buffer.front() == pending_pair.image_time &&
        img_time_buffer.front() + exposure_time_init == pending_pair.target_time &&
        img_buffer.front().data == pending_pair.image_data &&
        pending_pair.source_stamp_valid &&
        img_source_stamp_buffer.size() == img_time_buffer.size() &&
        img_source_stamp_buffer.front() == pending_pair.source_stamp_ns;
}

void LIVMapper::retirePendingPair(PendingLivoPair::Outcome outcome, bool consume_image) {
    // 配对被回收时任何仍待配对的表面扫描都必须中止，保证每次表面观测只有一个终止回调。
    closePendingSurfaceScan(false, nullptr, false, "pair_retired");
    if (consume_image && pendingImageMatches()) {
        if (!img_source_stamp_buffer.empty()) img_source_stamp_buffer.pop_front();
        img_buffer.pop_front();
        img_time_buffer.pop_front();
    }
    pending_pair.retire(outcome);
    LidarMeasures.measures.clear();
    LidarMeasures.lio_vio_flg = WAIT;
    lidar_pushed = false;
    // Current LIO publication and point/variance lists must never resurrect a
    // skipped pair. The next scan slice remains owned by pcl_proc_next.
    if (pcl_w_wait_pub) pcl_w_wait_pub->clear();
}

bool LIVMapper::completeScanCovers(const LidarMeasureGroup &meas, double target) const {
    if (!complete_scan_watermark || slam_mode_ != LIVO ||
        (meas.lio_vio_flg != WAIT && meas.lio_vio_flg != VIO) ||
        !scan_watermark.covers(meas.last_lio_update_time, target)) return false;
    // Legacy pending storage is copied verbatim to current. This shortcut is
    // valid only if every such point belongs before the new target. Do not
    // silently release pending points at/on the other side of an image boundary.
    if (meas.pcl_proc_next) {
        const float limit_ms = (target - meas.last_lio_update_time) * 1000.0f;
        for (const auto &p : meas.pcl_proc_next->points)
            if (!std::isfinite(p.curvature) || !(p.curvature < limit_ms)) return false;
    }
    return true;
}

bool LIVMapper::sync_packages(LidarMeasureGroup &meas) {
    if (complete_scan_watermark && (scan_watermark.failed || !ingress_queue.stats().failure.empty()))
        throw std::runtime_error("complete scan ingress failed: new owned run required");
    PendingPairExceptionGuard pair_exception_guard{pending_pair, same_pair_vio_handoff};
    fastlivo_sync::Attempt sync_observation(*this, meas);
    // BOUNDARY_TIMING_BEGIN sync_packages
    fastlivo_timing::Scope timing_sync_packages(13);
    // BOUNDARY_TIMING_END sync_packages
    // fprintf(stderr, "[ sync ] enter, lid=%d img=%d imu=%d mode=%d\n",
    //  (int)!lid_raw_data_buffer.empty(), (int)!img_buffer.empty(), (int)!imu_buffer.empty(), (int)slam_mode_); fflush(stderr);
    if (same_pair_vio_handoff && slam_mode_ == LIVO && pending_pair.active()) {
        if (meas.lio_vio_flg == LIO) {
            if (!pendingImageMatches()) {
                retirePendingPair(PendingLivoPair::IdentityChanged, false);
                return sync_observation.result(fastlivo_sync::PairIdentityChanged, false);
            }
            if (pending_pair.phase == PendingLivoPair::Skip) {
                retirePendingPair(pending_pair.outcome, true);
                return sync_observation.result(fastlivo_sync::PairSkipped, false);
            }
            if (pending_pair.phase != PendingLivoPair::LioReady)
                return sync_observation.result(fastlivo_sync::PairLioUnfinished, false);
            if (meas.last_lio_update_time != pending_pair.target_time || p_imu->imu_need_init) {
                retirePendingPair(PendingLivoPair::InvalidOutput, true);
                return sync_observation.result(fastlivo_sync::PairSkipped, false);
            }
            // Existing LIO->VIO branch below consumes only this image. All point
            // and IMU coverage was already checked before selecting this LIO.
        } else {
            // Do not select another LIO while VIO still owns state/map pointers.
            return sync_observation.result(fastlivo_sync::PairVioUnfinished, false);
        }
    } else if (same_pair_vio_handoff && slam_mode_ == LIVO && meas.lio_vio_flg == LIO) {
        // A stage flag alone must never revive an absent/retired pair.
        return sync_observation.result(fastlivo_sync::PairLioUnfinished, false);
    }
    const bool ready_pair = same_pair_vio_handoff && slam_mode_ == LIVO &&
        pending_pair.phase == PendingLivoPair::LioReady;
    const bool certified_pending = !img_time_buffer.empty() && meas.pcl_proc_next &&
        !meas.pcl_proc_next->empty() && completeScanCovers(meas, img_time_buffer.front() + exposure_time_init);
    if (!ready_pair && !certified_pending && lid_raw_data_buffer.empty() && lidar_en)
        return sync_observation.result(fastlivo_sync::RawEmpty, false);
    if (img_buffer.empty() &&
        img_en) { /* fprintf(stderr, "[ sync ] no img, return false\n"); fflush(stderr); */
        return sync_observation.result(fastlivo_sync::ImageEmpty, false);
    }
    if (!ready_pair && imu_buffer.empty() &&
        imu_en) { /* fprintf(stderr, "[ sync ] no imu, return false\n"); fflush(stderr); */
        return sync_observation.result(fastlivo_sync::ImuEmpty, false);
    }

    switch (slam_mode_) {
    case ONLY_LIO: {
        // An oracle/static mask may legitimately remove every return. Consume
        // sparse frames explicitly; leaving one at the head blocks all later
        // sensor evidence. No points or IMU measurements are synthesized.
        while (!lidar_pushed) {
            size_t points;
            double stamp;
            {
                std::lock_guard<std::mutex> lock(mtx_buffer);
                if (lid_raw_data_buffer.empty())
                    return sync_observation.result(fastlivo_sync::SparseDrainEmpty, false);
                const auto &cloud = lid_raw_data_buffer.front().cloud;
                if (cloud && cloud->points.size() > 1)
                    break;
                points = cloud ? cloud->points.size() : 0;
                stamp = lid_header_time_buffer.front();
                lid_raw_data_buffer.pop_front();
                lid_header_time_buffer.pop_front();
            }
            ++lio_sparse_cloud_drops;
            RCLCPP_WARN(this->node->get_logger(),
                        "[LIO] dropped sparse cloud stamp=%.9f points=%zu count=%llu",
                        stamp, points, static_cast<unsigned long long>(lio_sparse_cloud_drops));
        }
        if (meas.last_lio_update_time < 0.0)
            meas.last_lio_update_time = lid_header_time_buffer.front();
        if (!lidar_pushed) {
            // If not push the lidar into measurement data buffer
            meas.lidar = lid_raw_data_buffer.front().cloud; // push the first lidar topic

            meas.lidar_frame_beg_time =
                lid_header_time_buffer.front(); // generate lidar_frame_beg_time
            // Per-point curvature holds the offset from the frame header in
            // milliseconds; dividing by 1000 converts it to seconds.
            meas.lidar_frame_end_time =
                meas.lidar_frame_beg_time +
                meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
            if (p_pre->lidar_type == 0 || p_pre->lidar_type == OUST64) {
                // UndistortPcl offsets reference the previous propagation end,
                // not this scan's header. Rebase a working copy, preserving raw
                // Ouster relative timing (including gaps between scans).
                meas.pcl_proc_cur.reset(new PointCloudXYZI(*meas.lidar));
                const float header_offset_ms =
                    (meas.lidar_frame_beg_time - meas.last_lio_update_time) * 1000.0f;
                for (auto &point : meas.pcl_proc_cur->points)
                    point.curvature += header_offset_ms;
            } else {
                meas.pcl_proc_cur = meas.lidar;
            }
            lidar_pushed = true; // flag
        }

        if (imu_en &&
            last_timestamp_imu < meas.lidar_frame_end_time) { // waiting imu message needs to be
            // larger than _lidar_frame_end_time,
            // make sure complete propagate.
            // ROS_ERROR("out sync");
            return sync_observation.result(fastlivo_sync::WaitScanImu, false);
        }

        struct MeasureGroup m{}; // unused VIO fields are deterministic in LIO diagnostics.

        m.imu.clear();
        m.lio_time = meas.lidar_frame_end_time;
        mtx_buffer.lock();
        while (!imu_buffer.empty()) {
            if (stamp2Sec(imu_buffer.front()->header.stamp) > meas.lidar_frame_end_time)
                break;
            m.imu.push_back(imu_buffer.front());
            imu_buffer.pop_front();
        }
        lid_raw_data_buffer.pop_front();
        lid_header_time_buffer.pop_front();
        mtx_buffer.unlock();
        sig_buffer.notify_all();

        meas.lio_vio_flg = LIO; // process lidar topic, so timestamp should be lidar scan end.
        meas.measures.push_back(m);
        // ROS_INFO("ONlY HAS LiDAR and IMU, NO IMAGE!");
        lidar_pushed = false; // sync one whole lidar scan.
        return sync_observation.result(fastlivo_sync::OnlyLioSelected, true);

        break;
    }

    case LIVO: {
        /*** For LIVO mode, the time of LIO update is set to be the same as VIO, LIO
     * first than VIO imediatly ***/
        EKF_STATE last_lio_vio_flg = meas.lio_vio_flg;
        // fprintf(stderr, "[ sync ] LIVO, last_flg=%d\n", (int)last_lio_vio_flg); fflush(stderr);
        // double t0 = omp_get_wtime();
        switch (last_lio_vio_flg) {
        // double img_capture_time = meas.lidar_frame_beg_time + exposure_time_init;
        case WAIT:
        case VIO: {
            if (same_pair_vio_handoff &&
                (img_source_stamp_buffer.size() != img_time_buffer.size() ||
                 img_buffer.size() != img_time_buffer.size()))
                throw std::runtime_error("LIVO source image stamp queue identity mismatch");
            const bool instantaneous_lidar = p_pre->lidar_type == 0;
            // Conversion through double seconds can round an exact ROS stamp by
            // two nanoseconds. This tolerance applies only to instantaneous frames.
            const double instantaneous_time_tolerance = instantaneous_lidar ? 5e-9 : 0.0;
            // fprintf(stderr, "[ sync ] WAIT/VIO, img_t_buf=%zu\n", img_time_buffer.size()); fflush(stderr);
            double img_capture_time = img_time_buffer.front() + exposure_time_init;
            // fprintf(stderr, "[ sync ] img_cap_time=%.6f last_lio=%.6f\n", img_capture_time, meas.last_lio_update_time); fflush(stderr);
            /*** has img topic, but img topic timestamp larger than lidar end time,
       * process lidar topic. After LIO update, the meas.lidar_frame_end_time
       * will be refresh. ***/
            if (meas.last_lio_update_time < 0.0) {
                meas.last_lio_update_time = lid_header_time_buffer.front();
                // In simulation, camera may start before LiDAR, causing buffered image
                // timestamps to be older than the first LiDAR time. Use the earlier of
                // the two as the reference to avoid discarding valid images.
                // Certified cold startup starts at the first actual interval,
                // never before it. Older camera frames still use OldImageDropped.
                // Do not reseed an already nonnegative previous estimator time.
                if (!complete_scan_watermark && !img_time_buffer.empty() && img_time_buffer.front() < meas.last_lio_update_time)
                    meas.last_lio_update_time = img_time_buffer.front();
            }

            // Safety: check for empty point cloud (Gazebo may emit empty scans)
            const bool certified_coverage = completeScanCovers(meas, img_capture_time);
            auto last_pcl = lid_raw_data_buffer.empty() ? PointCloudXYZI::Ptr() : lid_raw_data_buffer.back().cloud;
            if (!certified_coverage && (!last_pcl || last_pcl->points.empty())) {
                fprintf(stderr, "[ sync ] empty point cloud, skip (ptr=%p ptsize=%zu buf=%zu)\n",
                        (void *)last_pcl.get(), last_pcl ? last_pcl->points.size() : 0UL,
                        lid_raw_data_buffer.size());
                fflush(stderr);
                return sync_observation.result(fastlivo_sync::RawTailEmpty, false);
            }
            double lid_newest_time = certified_coverage ? fastlivo_scan::seconds(scan_watermark.end_ns) :
                lid_header_time_buffer.back() + last_pcl->points.back().curvature / double(1000);
            double imu_newest_time = stamp2Sec(imu_buffer.back()->header.stamp);
            // fprintf(stderr, "[ sync ] lid_newest=%.6f imu_newest=%.6f\n", lid_newest_time, imu_newest_time); fflush(stderr);

            if (img_capture_time < meas.last_lio_update_time + 0.00001) {
                img_buffer.pop_front();
                img_time_buffer.pop_front();
                if (!img_source_stamp_buffer.empty()) img_source_stamp_buffer.pop_front();
                RCLCPP_ERROR(this->node->get_logger(), "[ Data Cut ] Throw one image frame! \n");
                return sync_observation.result(fastlivo_sync::OldImageDropped, false);
            }

            // Explicit certified mode never falls back to a later tail point
            // across missing/earlier coverage. Default-off remains legacy.
            if (complete_scan_watermark && !certified_coverage)
                return sync_observation.result(fastlivo_sync::WaitPointCoverage, false);
            if (img_capture_time > lid_newest_time + instantaneous_time_tolerance) {
                // fprintf(stderr, "[ sync ] img too new (LiDAR), return false\n"); fflush(stderr);
                return sync_observation.result(fastlivo_sync::WaitPointCoverage, false);
            }
            // Relaxed IMU check for simulation: IMU may lag behind LiDAR/Camera
            // in Gazebo due to physics vs rendering clock differences.
            // IMU data will be accumulated as available in processImu.
            if (imu_newest_time <
                (require_complete_imu ? img_capture_time : meas.last_lio_update_time + 0.01)) {
                return sync_observation.result(fastlivo_sync::WaitImageImu, false);
            }

            // fprintf(stderr, "[ sync ] creating MeasureGroup...\n"); fflush(stderr);
            struct MeasureGroup m;

            // printf("[ Data Cut ] LIO \n");
            // printf("[ Data Cut ] img_capture_time: %lf \n", img_capture_time);
            m.imu.clear();
            m.lio_time = img_capture_time;
            mtx_buffer.lock();
            while (!imu_buffer.empty()) {
                if (stamp2Sec(imu_buffer.front()->header.stamp) > m.lio_time)
                    break;

                if (stamp2Sec(imu_buffer.front()->header.stamp) > meas.last_lio_update_time)
                    m.imu.push_back(imu_buffer.front());

                imu_buffer.pop_front();
                // printf("[ Data Cut ] imu time: %lf \n",
                // stamp2Sec(imu_buffer.front()->header.stamp));
            }
            mtx_buffer.unlock();
            sig_buffer.notify_all();
            if (sensor_sync_diagnostics) {
                RCLCPP_INFO(node->get_logger(),
                            "[DEMO_SYNC] camera=%.9f lidar_newest=%.9f imu_newest=%.9f imu_last_used=%.9f imu_count=%zu complete=%d",
                            img_capture_time, lid_newest_time, imu_newest_time,
                            m.imu.empty() ? -1.0 : stamp2Sec(m.imu.back()->header.stamp),
                            m.imu.size(), static_cast<int>(imu_newest_time >= img_capture_time));
            }

            *(meas.pcl_proc_cur) = *(meas.pcl_proc_next);
            PointCloudXYZI().swap(*meas.pcl_proc_next);

            int lid_frame_num = lid_raw_data_buffer.size();
            int max_size = meas.pcl_proc_cur->size() + 24000 * lid_frame_num;
            meas.pcl_proc_cur->reserve(max_size);
            meas.pcl_proc_next->reserve(max_size);
            // deque<PointCloudXYZI::Ptr> lidar_buffer_tmp;

            while (!lid_raw_data_buffer.empty()) {
                if (lid_header_time_buffer.front() >
                    img_capture_time + instantaneous_time_tolerance)
                    break;
                const auto &paired = lid_raw_data_buffer.front();
                if (paired.cloud->size() > 65536 ||
                    meas.pcl_proc_cur->size() + meas.pcl_proc_next->size() + paired.cloud->size() >
                        131072)
                    throw std::runtime_error("LiDAR merge capacity");
                auto pcl(paired.cloud->points);
                double frame_header_time(lid_header_time_buffer.front());
                float max_offs_time_ms = (m.lio_time - frame_header_time) * 1000.0f;

                for (int i = 0; i < pcl.size(); i++) {
                    auto pt = pcl[i];
                    const bool current_point =
                        instantaneous_lidar
                            ? frame_header_time <= img_capture_time + instantaneous_time_tolerance
                            : pcl[i].curvature < max_offs_time_ms;
                    if (current_point) {
                        const double point_frame_time =
                            instantaneous_lidar && std::abs(frame_header_time - img_capture_time) <=
                                                       instantaneous_time_tolerance
                                ? img_capture_time
                                : frame_header_time;
                        pt.curvature += (point_frame_time - meas.last_lio_update_time) * 1000.0f;
                        if (meas.pcl_proc_cur->size() >= 65536)
                            throw std::runtime_error("LiDAR current point capacity");
                        meas.pcl_proc_cur->points.push_back(pt);
                    } else {
                        pt.curvature += (frame_header_time - m.lio_time) * 1000.0f;
                        if (meas.pcl_proc_next->size() >= 65536)
                            throw std::runtime_error("LiDAR next point capacity");
                        meas.pcl_proc_next->points.push_back(pt);
                    }
                }
                lid_raw_data_buffer.pop_front();
                lid_header_time_buffer.pop_front();
            }

            if (sensor_sync_diagnostics && instantaneous_lidar && !meas.pcl_proc_cur->empty()) {
                auto offsets =
                    std::minmax_element(meas.pcl_proc_cur->begin(), meas.pcl_proc_cur->end(),
                                        [](const PointType &a, const PointType &b) {
                                            return a.curvature < b.curvature;
                                        });
                RCLCPP_INFO(node->get_logger(),
                            "[DEMO_LIDAR_SLICE] camera=%.9f previous=%.9f points=%zu offset_min_ms=%.6f offset_max_ms=%.6f pending=%zu",
                            img_capture_time, meas.last_lio_update_time, meas.pcl_proc_cur->size(),
                            offsets.first->curvature, offsets.second->curvature,
                            meas.pcl_proc_next->size());
            }

            pending_pair.begin(img_time_buffer.front(), img_capture_time, img_buffer.front().data,
                img_source_stamp_buffer.empty() ? 0 : img_source_stamp_buffer.front(),
                img_source_stamp_buffer.size() == img_time_buffer.size());
            if (same_pair_vio_handoff) meas.measures.clear();
            meas.measures.push_back(m);
            meas.lio_vio_flg = LIO;
            if (p_pre->lidar_type == OUST64)
                std::stable_sort(meas.pcl_proc_cur->begin(), meas.pcl_proc_cur->end(),
                                 [](const PointType &a, const PointType &b) {
                                     return a.curvature < b.curvature;
                                 });
            // meas.last_lio_update_time = m.lio_time;
            // printf("!!! meas.lio_vio_flg: %d \n", meas.lio_vio_flg);
            // printf("[ Data Cut ] pcl_proc_cur number: %d \n", meas.pcl_proc_cur
            // ->points.size()); printf("[ Data Cut ] LIO process time: %lf \n",
            // omp_get_wtime() - t0);
            return sync_observation.result(fastlivo_sync::LivoLioSelected, true);
        }

        case LIO: {
            // No new raw cloud or IMU is read here. Preserve the original
            // zero-duration VIO Process2 and posterior-to-prior handoff.
            struct MeasureGroup m;
            m.vio_time = same_pair_vio_handoff ? pending_pair.target_time
                                               : img_time_buffer.front() + exposure_time_init;
            m.lio_time = meas.last_lio_update_time;
            m.img = img_buffer.front();
            {
                std::lock_guard<std::mutex> lock(mtx_buffer);
                img_buffer.pop_front();
                img_time_buffer.pop_front();
                if (!img_source_stamp_buffer.empty()) img_source_stamp_buffer.pop_front();
            }
            meas.measures.clear();
            meas.measures.push_back(m);
            meas.lio_vio_flg = VIO;
            pending_pair.phase = PendingLivoPair::VioSelected;
            lidar_pushed = false;
            sig_buffer.notify_all();
            return sync_observation.result(fastlivo_sync::LivoVioSelected, true);
        }

        default: {
            // printf("!! WRONG EKF STATE !!");
            return sync_observation.result(fastlivo_sync::InvalidStage, false);
        }
            // return false;
        }
        break;
    }

    case ONLY_LO: {
        if (!lidar_pushed) {
            // If not in lidar scan, need to generate new meas
            if (lid_raw_data_buffer.empty())
                return sync_observation.result(fastlivo_sync::OnlyLoEmpty, false);
            meas.lidar = lid_raw_data_buffer.front().cloud; // push the first lidar topic
            meas.lidar_frame_beg_time = lid_header_time_buffer.front(); // generate lidar_beg_time
            meas.lidar_frame_end_time =
                meas.lidar_frame_beg_time +
                meas.lidar->points.back().curvature / double(1000); // calc lidar scan end time
            lidar_pushed = true;
        }
        struct MeasureGroup m; // standard method to keep imu message.
        m.lio_time = meas.lidar_frame_end_time;
        mtx_buffer.lock();
        lid_raw_data_buffer.pop_front();
        lid_header_time_buffer.pop_front();
        mtx_buffer.unlock();
        sig_buffer.notify_all();
        lidar_pushed = false;  // sync one whole lidar scan.
        meas.lio_vio_flg = LO; // process lidar topic, so timestamp should be lidar scan end.
        meas.measures.push_back(m);
        return sync_observation.result(fastlivo_sync::OnlyLoSelected, true);
        break;
    }

    default: {
        printf("!! WRONG SLAM TYPE !!");
        return sync_observation.result(fastlivo_sync::InvalidMode, false);
    }
    }
    RCLCPP_ERROR(this->node->get_logger(), "out sync");
}

// Ingress packet kinds: 0 = propagation tick, 1 = IMU, 2 = LiDAR cloud,
// 3 = image. admit() assigns a global sequence and commit_ingress() replays
// that admitted order on the owner thread. The sequence reflects actual
// admission timing; it is not independent of receiver-thread scheduling.
void LIVMapper::admit_ingress(const std::shared_ptr<IngressPacket> &p) {
    p->raw_enqueue_wall_ns = pipeline_wall();
    if (p->kind < 2)
        p->ready_enqueue_wall_ns = p->raw_enqueue_wall_ns;
    p->receive_cpu_end = ingress_thread_cpu();
    const auto sequence = ingress_queue.admit(p, p->reserved_bytes, p->kind);
    if (!sequence) {
        const auto stats = ingress_queue.stats();
        if (!stats.failure.empty()) {
            rejected_ingress = p;
            throw std::runtime_error(stats.failure);
        }
        return;
    }
    if (p->kind >= 2 && pipeline_mode != "staged") {
        std::shared_ptr<IngressPacket> claimed;
        if (!ingress_queue.take(sequence, claimed))
            throw std::logic_error("inline decoder claim failed");
        decode_ingress(claimed);
    }
    if (pipeline_mode == "serial")
        commit_ingress();
}
void LIVMapper::receive_complete_scan(const fastlivo_scan::Certificate::ConstSharedPtr &scan) {
    if (!complete_scan_watermark || !ingress_enabled)
        throw std::runtime_error("complete scan requires enabled ordered ingress");
    // Aliasing shared_ptr binds the message lifetime and exact cloud object.
    sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud(scan, &scan->cloud);
    receive_cloud_packet(cloud, scan);
}
void LIVMapper::receive_cloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg) {
    receive_cloud_packet(msg, nullptr);
}
void LIVMapper::receive_cloud_packet(const sensor_msgs::msg::PointCloud2::ConstSharedPtr &msg,
                                    const fastlivo_scan::Certificate::ConstSharedPtr &scan) {
    if (complete_scan_watermark && !scan) {
        // Receiver must not mutate estimator-owner watermark state.
        ingress_queue.fail("complete scan mode rejects uncertified raw cloud ingress");
        throw std::runtime_error("complete scan mode rejects uncertified raw cloud ingress");
    }
    if (!ingress_enabled) {
        standard_pcl_cbk(msg);
        return;
    }
    auto p = std::make_shared<IngressPacket>();
    p->kind = 2;
    p->receipt = diag_receipt();
    p->receipt_wall_ns = uint64_t(p->receipt * 1e9);
    p->receive_cpu_begin = ingress_thread_cpu();
    p->receive_tid = syscall(SYS_gettid);
    p->source_ns = diag_stamp(msg->header.stamp);
    p->cloud_message = msg;
    p->complete_scan = scan;
    try {
        const auto count = pipeline_mul(msg->width, msg->height);
        if (count > 65536 || msg->data.size() > 2 * 1024 * 1024)
            throw std::runtime_error("LiDAR raw message capacity");
        p->reserved_bytes =
            pipeline_add(sizeof(*p) + sizeof(*msg) * 2,
                         pipeline_add(pipeline_mul(msg->data.capacity(), 2),
                                      pipeline_mul(count, 3 * sizeof(PointType) +
                                                              2 * sizeof(pcl::PointXYZI) + 32)));
        p->reserved_bytes =
            pipeline_add(p->reserved_bytes, pipeline_mul(msg->fields.capacity(),
                                                         sizeof(sensor_msgs::msg::PointField)));
        for (const auto &f : msg->fields)
            p->reserved_bytes = pipeline_add(p->reserved_bytes, f.name.capacity());
        p->reserved_bytes = pipeline_add(p->reserved_bytes, msg->header.frame_id.capacity());
        if (scan) p->reserved_bytes = pipeline_add(p->reserved_bytes, sizeof(*scan) +
            scan->session_id.capacity() + scan->sensor_id.capacity() + scan->config_id.capacity());
    } catch (...) {
        p->reserved_bytes = std::numeric_limits<size_t>::max();
    }
    admit_ingress(p);
}
void LIVMapper::receive_image(const sensor_msgs::msg::Image::ConstSharedPtr &msg) {
    if (!ingress_enabled) {
        img_cbk(msg);
        return;
    }
    auto p = std::make_shared<IngressPacket>();
    p->kind = 3;
    p->receipt = diag_receipt();
    p->receipt_wall_ns = uint64_t(p->receipt * 1e9);
    p->receive_cpu_begin = ingress_thread_cpu();
    p->receive_tid = syscall(SYS_gettid);
    p->source_ns = diag_stamp(msg->header.stamp);
    p->image_message = msg;
    try {
        p->reserved_bytes =
            pipeline_add(sizeof(*p) + sizeof(*msg) * 2,
                         pipeline_add(pipeline_mul(msg->data.capacity(), 3),
                                      pipeline_mul(pipeline_mul(msg->width, msg->height), 32)));
        p->reserved_bytes =
            pipeline_add(p->reserved_bytes,
                         pipeline_add(msg->header.frame_id.capacity(), msg->encoding.capacity()));
    } catch (...) {
        p->reserved_bytes = std::numeric_limits<size_t>::max();
    }
    admit_ingress(p);
}
void LIVMapper::receive_imu(const sensor_msgs::msg::Imu::ConstSharedPtr &msg) {
    if (!ingress_enabled) {
        imu_cbk(msg);
        return;
    }
    auto p = std::make_shared<IngressPacket>();
    p->kind = 1;
    p->receipt = diag_receipt();
    p->receipt_wall_ns = uint64_t(p->receipt * 1e9);
    p->receive_cpu_begin = ingress_thread_cpu();
    p->receive_tid = syscall(SYS_gettid);
    p->source_ns = diag_stamp(msg->header.stamp);
    p->imu_message = msg;
    p->reserved_bytes = sizeof(*p) + sizeof(*msg) * 2 + msg->header.frame_id.capacity();
    p->ready_enqueue_wall_ns = p->receipt_wall_ns;
    admit_ingress(p);
}
void LIVMapper::receive_tick() {
    if (!ingress_enabled) {
        imu_prop_callback();
        return;
    }
    auto p = std::make_shared<IngressPacket>();
    p->kind = 0;
    p->receipt = diag_receipt();
    p->receipt_wall_ns = uint64_t(p->receipt * 1e9);
    p->receive_cpu_begin = ingress_thread_cpu();
    p->receive_tid = syscall(SYS_gettid);
    p->reserved_bytes = sizeof(*p);
    p->ready_enqueue_wall_ns = p->receipt_wall_ns;
    admit_ingress(p);
}
void LIVMapper::decode_ingress(const std::shared_ptr<IngressPacket> &p) {
    p->decoder_pop_wall_ns = pipeline_wall();
    p->decode_tid = syscall(SYS_gettid);
    p->decode_begin_wall_ns = pipeline_wall();
    p->decode_cpu_begin = ingress_thread_cpu();
    try {
        if (p->kind == 2) {
            if (p->complete_scan) fastlivo_scan::validate(*p->complete_scan, p->cloud_message.get());
            p->cloud.reset(new PointCloudXYZI());
            p_pre->process(p->cloud_message, p->cloud);
        } else if (p->kind == 3)
            p->image = getImageFromMsg(p->image_message);
        else
            throw std::logic_error("invalid decoder kind");
    } catch (...) {
        p->decode_error = std::current_exception();
    }
    if (p->kind == 2) {
        PointCloudXYZI empty;
        empty.swap(p_pre->pl_surf);
        PointCloudXYZI empty2;
        empty2.swap(p_pre->pl_corn);
        PointCloudXYZI empty3;
        empty3.swap(p_pre->pl_full);
    }
    p->decode_cpu_end = ingress_thread_cpu();
    p->decode_end_wall_ns = pipeline_wall();
    p->decoded_at = diag_receipt();
    p->ready_enqueue_wall_ns = pipeline_wall();
    ingress_queue.ready(p->sequence);
}
void LIVMapper::lifecycle_ingress(const char *event) {
    if (!ingress_started || !ingress_lifecycle.is_open())
        return;
    const auto s = ingress_queue.stats();
    ingress_lifecycle << event << ',' << pipeline_wall() << ',' << ingress_thread_cpu() << ','
                      << syscall(SYS_gettid) << ',' << s.accepted << ',' << s.delivered << ','
                      << s.committed << ',' << s.pending << ',' << s.inflight << ',' << s.ready
                      << ',' << s.bytes << ',' << int(rclcpp::ok()) << '\n';
    if (!ingress_lifecycle)
        throw std::runtime_error("pipeline lifecycle trace failure");
}
void LIVMapper::start_ingress() {
    if (!ingress_enabled)
        return;
    const bool trace = std::getenv("FASTLIVO_INGRESS_TRACE") &&
                       std::string(std::getenv("FASTLIVO_INGRESS_TRACE")) == "1";
    if (trace) {
        ingress_trace.open((log_directory / "pipeline_v19_events.csv").string());
        ingress_lifecycle.open((log_directory / "pipeline_v19_lifecycle.csv").string());
        if (!ingress_trace || !ingress_lifecycle)
            throw std::runtime_error("cannot open V19 traces");
    }
    ingress_started = true;
    if (trace) {
        ingress_trace
            << "sequence,kind,source_ns,receipt_wall_ns,raw_enqueue_wall_ns,decoder_pop_wall_ns,decode_begin_wall_ns,decode_end_wall_ns,ready_enqueue_wall_ns,owner_pop_wall_ns,commit_end_wall_ns,receive_tid,decode_tid,owner_tid,receive_cpu_begin_ns,receive_cpu_end_ns,decode_cpu_begin_ns,decode_cpu_end_ns,owner_cpu_begin_ns,owner_cpu_end_ns,reserved_bytes,pending_after_commit,bytes_after_commit\n";
        ingress_lifecycle << "event,wall_ns,thread_cpu_ns,tid,accepted,delivered,committed,pending,inflight,ready,bytes,context_valid\n";
        lifecycle_ingress("start");
    }
    if (pipeline_mode == "staged") {
        cloud_decode_thread = std::thread([this] {
            pthread_setname_np(pthread_self(), "livo_cloud_dec");
            try {
                std::shared_ptr<IngressPacket> p;
                while (ingress_queue.wait_take(2, p))
                    decode_ingress(p);
            } catch (const std::exception &e) {
                ingress_queue.fail(std::string("cloud decoder: ") + e.what());
            } catch (...) {
                ingress_queue.fail("unknown cloud decoder exception");
            }
        });
        image_decode_thread = std::thread([this] {
            pthread_setname_np(pthread_self(), "livo_image_dec");
            try {
                std::shared_ptr<IngressPacket> p;
                while (ingress_queue.wait_take(3, p))
                    decode_ingress(p);
            } catch (const std::exception &e) {
                ingress_queue.fail(std::string("image decoder: ") + e.what());
            } catch (...) {
                ingress_queue.fail("unknown image decoder exception");
            }
        });
    }
    if (pipeline_mode != "serial") {
        ingress_executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
        ingress_executor->add_node(this->node);
        ingress_thread = std::thread([this] {
            pthread_setname_np(pthread_self(), "livo_rx");
            try {
                ingress_executor->spin();
            } catch (const std::exception &e) {
                ingress_queue.fail(std::string("receiver: ") + e.what());
            } catch (...) {
                ingress_queue.fail("unknown receiver exception");
            }
        });
    }
}
void LIVMapper::commit_ingress() {
    const auto initial = ingress_queue.stats();
    if (!initial.failure.empty())
        throw std::runtime_error(initial.failure);
    for (size_t i = 0; i < initial.pending; ++i) {
        if (!rclcpp::ok()) {
            ingress_queue.fail("context invalid before owner commit");
            throw std::runtime_error("context invalid before owner commit");
        }
        std::shared_ptr<IngressPacket> p;
        if (!ingress_queue.pop(p))
            break;
        if (p->sequence != ingress_committed + 1)
            throw std::runtime_error("pipeline sequence discontinuity");
        const auto owner_wall = pipeline_wall(), owner_cpu = ingress_thread_cpu();
        committing_ingress = p.get();
        try {
            if (p->kind == 2)
                standard_pcl_cbk(p->cloud_message);
            else if (p->kind == 3)
                img_cbk(p->image_message);
            else if (p->kind == 1)
                imu_cbk(p->imu_message);
            else if (p->kind == 0)
                imu_prop_callback();
            else
                throw std::runtime_error("invalid pipeline kind");
        } catch (...) {
            // PRIMARY_CALLBACK_DIAGNOSTIC_BEGIN
            const auto primary_exception = std::current_exception();
            if (complete_scan_watermark && p->kind == 2) scan_watermark.failed = true;
            committing_ingress = nullptr;
            try {
                std::rethrow_exception(primary_exception);
            } catch (const std::exception &callback_error) {
                std::fprintf(stderr,
                             "V19 primary callback failure: seq=%llu kind=%d source_ns=%llu cloud_points=%zu lidar_cloud_queue=%zu image_queue=%zu imu_queue=%zu what=%.512s\n",
                             static_cast<unsigned long long>(p->sequence), p->kind,
                             static_cast<unsigned long long>(p->source_ns),
                             p->cloud ? p->cloud->size() : 0, lid_raw_data_buffer.size(),
                             img_buffer.size(), imu_buffer.size(), callback_error.what());
            } catch (...) {
                std::fprintf(stderr,
                             "V19 primary callback failure: seq=%llu kind=%d source_ns=%llu cloud_points=%zu lidar_cloud_queue=%zu image_queue=%zu imu_queue=%zu what=non-std exception\n",
                             static_cast<unsigned long long>(p->sequence), p->kind,
                             static_cast<unsigned long long>(p->source_ns),
                             p->cloud ? p->cloud->size() : 0, lid_raw_data_buffer.size(),
                             img_buffer.size(), imu_buffer.size());
            }
            try {
                ingress_queue.fail("owner callback exception");
            } catch (...) {
            }
            std::rethrow_exception(primary_exception);
            // PRIMARY_CALLBACK_DIAGNOSTIC_END
        }
        committing_ingress = nullptr;
        const auto end_cpu = ingress_thread_cpu(), end_wall = pipeline_wall();
        ++ingress_committed;
        ingress_queue.acknowledge(p->sequence);
        const auto s = ingress_queue.stats();
        if (ingress_trace.is_open()) {
            ingress_trace << p->sequence << ',' << p->kind << ',' << p->source_ns << ','
                          << p->receipt_wall_ns << ',' << p->raw_enqueue_wall_ns << ','
                          << p->decoder_pop_wall_ns << ',' << p->decode_begin_wall_ns << ','
                          << p->decode_end_wall_ns << ',' << p->ready_enqueue_wall_ns << ','
                          << owner_wall << ',' << end_wall << ',' << p->receive_tid << ','
                          << p->decode_tid << ',' << syscall(SYS_gettid) << ','
                          << p->receive_cpu_begin << ',' << p->receive_cpu_end << ','
                          << p->decode_cpu_begin << ',' << p->decode_cpu_end << ',' << owner_cpu
                          << ',' << end_cpu << ',' << p->reserved_bytes << ',' << s.pending << ','
                          << s.bytes << '\n';
            if (!ingress_trace)
                throw std::runtime_error("pipeline event trace failure");
        }
    }
}
void LIVMapper::stop_ingress(bool normal) {
    pending_pair.retire(PendingLivoPair::Aborted);
    // 入口停机的同一刻终止仍待配对的表面扫描，避免拖到下一次扫描或析构才收尾。
    closePendingSurfaceScan(false, nullptr, false, "stop_ingress");
    if (!ingress_started || ingress_stopped)
        return;
    ingress_stopped = true;
    const bool context_valid = rclcpp::ok();
    if (!normal || !context_valid)
        ingress_queue.fail(context_valid ? "emergency/exception stop"
                                         : "ROS context invalid at stop");
    std::exception_ptr cleanup_error;
    try {
        lifecycle_ingress("receiver_cancel_begin");
        if (imu_prop_timer)
            imu_prop_timer->cancel();
        if (ingress_executor)
            ingress_executor->cancel();
        if (ingress_thread.joinable())
            ingress_thread.join();
        lifecycle_ingress("receiver_joined");
        ingress_queue.stop_admission();
        lifecycle_ingress("admission_close");
        if (cloud_decode_thread.joinable())
            cloud_decode_thread.join();
        if (image_decode_thread.joinable())
            image_decode_thread.join();
        lifecycle_ingress("decoders_joined");
        if (normal && rclcpp::ok() && ingress_queue.stats().failure.empty()) {
            lifecycle_ingress("owner_drain_begin");
            commit_ingress();
            ingress_queue.close();
            lifecycle_ingress("owner_drain_complete");
        } else
            ingress_queue.abandon();
    } catch (...) {
        cleanup_error = std::current_exception();
        ingress_queue.fail("normal drain/cleanup exception");
        ingress_queue.stop_admission();
        if (ingress_executor) {
            try {
                ingress_executor->cancel();
            } catch (...) {
            }
        }
        if (ingress_thread.joinable())
            ingress_thread.join();
        if (cloud_decode_thread.joinable())
            cloud_decode_thread.join();
        if (image_decode_thread.joinable())
            image_decode_thread.join();
        ingress_queue.abandon();
    }
    if (ingress_executor) {
        try {
            ingress_executor->remove_node(this->node);
        } catch (...) {
            ingress_queue.fail("executor removal failure");
        }
        ingress_executor.reset();
    }
    if (ingress_trace.is_open()) {
        ingress_trace.flush();
        if (!ingress_trace)
            ingress_queue.fail("input event trace flush failed");
    }
    if (ingress_lifecycle.is_open()) {
        ingress_lifecycle.flush();
        if (!ingress_lifecycle)
            ingress_queue.fail("input lifecycle trace flush failed");
    }
    const auto s = ingress_queue.stats();
    const bool completed = normal && context_valid && rclcpp::ok() && s.failure.empty() &&
                           !s.canceled && !s.closed_rejections && !s.pending &&
                           s.accepted == s.delivered && s.accepted == s.committed &&
                           s.committed == ingress_committed;
    std::ofstream out((log_directory / "pipeline_v19_summary.json").string());
    out << "{\"schema\":\"staged_input_pipeline_v19/v1\",\"mode\":" << pipeline_json(pipeline_mode)
        << ",\"image_copy_opt\":" << int(image_copy_opt)
        << ",\"count_limit\":512,\"byte_limit\":67108864,\"trace_schema\":\"pipeline_v19_events/v1\",\"trace_columns\":23,\"normal_completed\":"
        << (completed ? "true" : "false")
        << ",\"context_valid_at_drain\":" << (context_valid ? "true" : "false")
        << ",\"accepted\":" << s.accepted << ",\"delivered\":" << s.delivered
        << ",\"committed\":" << s.committed << ",\"pending\":" << s.pending
        << ",\"inflight\":" << s.inflight << ",\"ready\":" << s.ready << ",\"bytes\":" << s.bytes
        << ",\"peak_pending\":" << s.peak_pending << ",\"peak_bytes\":" << s.peak_bytes
        << ",\"canceled\":" << s.canceled << ",\"rejected_capacity\":" << s.rejected
        << ",\"closed_rejections\":" << s.closed_rejections
        << ",\"failure\":" << pipeline_json(s.failure) << ",\"uncommitted_packets\":[";
    bool first = true;
    for (const auto &row : ingress_queue.remaining()) {
        if (!first)
            out << ',';
        first = false;
        out << "{\"seq\":" << row.sequence << ",\"kind\":" << row.kind
            << ",\"source_ns\":" << row.packet->source_ns << ",\"stage\":" << int(row.stage)
            << ",\"reason\":" << pipeline_json(s.failure) << '}';
    }
    out << "],\"rejected_packet\":";
    if (rejected_ingress)
        out << "{\"kind\":" << rejected_ingress->kind
            << ",\"source_ns\":" << rejected_ingress->source_ns
            << ",\"reason\":" << pipeline_json(s.failure) << '}';
    else
        out << "null";
    out << "}\n";
    out.flush();
    if (!out)
        throw std::runtime_error("V19 summary write failed");
    ingress_trace.close();
    ingress_lifecycle.close();
    if (cleanup_error)
        std::rethrow_exception(cleanup_error);
    if (!completed)
        throw std::runtime_error("V19 pipeline stop failed: " + s.failure);
}
