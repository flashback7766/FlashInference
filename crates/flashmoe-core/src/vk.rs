use anyhow::{Result, anyhow, bail};
use ash::vk;
use std::ffi::CStr;
use std::sync::Arc;

pub struct DeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub driver_version: u32,
    pub subgroup_size: u32,
    pub float16: bool,
    pub int8: bool,
    pub integer_dot: bool,
    pub subgroup_size_control: bool,
    pub buffer_device_address: bool,
    pub timeline_semaphore: bool,
    pub storage_buffer_16: bool,
}

struct Features {
    core: vk::PhysicalDeviceFeatures,
    f12: vk::PhysicalDeviceVulkan12Features<'static>,
    f13: vk::PhysicalDeviceVulkan13Features<'static>,
    f16i8: vk::PhysicalDeviceShaderFloat16Int8Features<'static>,
    dot: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    subgroup: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
    storage16: vk::PhysicalDevice16BitStorageFeatures<'static>,
}

pub struct Context {
    // `Entry::load` owns the libvulkan handle. It must outlive the instance
    // and device, otherwise their dispatch pointers dangle when it unloads.
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: Arc<ash::Device>,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub mem_properties: vk::PhysicalDeviceMemoryProperties,
    pub info: DeviceInfo,
    pub has_device_address: bool,
    pub has_external_memory_host: bool,
    pub spin_fence: bool,
    pub no_wave32: bool,
    submit: std::sync::Mutex<SubmitState>,
}

struct SubmitState {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Context {
    pub fn new() -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| anyhow!("failed to load the Vulkan loader: {e:?}"))?;

        let app = vk::ApplicationInfo::default()
            .application_name(c"flashmoe")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);
        let instance_ci = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&instance_ci, None) }
            .map_err(|e| anyhow!("create_instance: {e:?}"))?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| anyhow!("enumerate_physical_devices: {e:?}"))?;
        if physical_devices.is_empty() {
            bail!("no Vulkan physical devices");
        }

        let mut best: Option<(i32, vk::PhysicalDevice, u32)> = None;
        for pd in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(family) = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };

            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let mut score = match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 40,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 30,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 20,
                vk::PhysicalDeviceType::CPU => 0,
                _ => 10,
            };
            if name.contains("Radeon") || name.contains("AMD") {
                score += 5;
            }
            if best.is_none_or(|(best_score, _, _)| score > best_score) {
                best = Some((score, pd, family as u32));
            }
        }

        let Some((_, physical_device, queue_family)) = best else {
            bail!("no Vulkan device with a compute queue");
        };
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let features = query_features(&instance, physical_device);
        let subgroup = query_subgroup(&instance, physical_device);

        let priorities = [1.0f32];
        let queue_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];

        let mut f12 = features.f12;
        let mut f13 = features.f13;
        let mut f16i8 = features.f16i8;
        let mut dot = features.dot;
        let mut subgroup_control = features.subgroup;
        let mut storage16 = features.storage16;

        let device_extensions = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .map_err(|e| anyhow!("enumerate_device_extension_properties: {e:?}"))?;
        let has_external_memory_host = device_extensions.iter().any(|extension| {
            let name = unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) };
            name == ash::ext::external_memory_host::NAME
        });
        let enabled_extensions: Vec<*const std::ffi::c_char> = if has_external_memory_host {
            vec![ash::ext::external_memory_host::NAME.as_ptr()]
        } else {
            Vec::new()
        };

        let device_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_features(&features.core)
            .enabled_extension_names(&enabled_extensions)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut f16i8)
            .push_next(&mut dot)
            .push_next(&mut subgroup_control)
            .push_next(&mut storage16);

        let device = unsafe { instance.create_device(physical_device, &device_ci, None) }
            .map_err(|e| anyhow!("create_device: {e:?}"))?;
        let device = Arc::new(device);
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let mem_properties = unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let info = DeviceInfo {
            name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_type: props.device_type,
            api_version: props.api_version,
            driver_version: props.driver_version,
            subgroup_size: subgroup.subgroup_size,
            float16: features.f16i8.shader_float16 == vk::TRUE,
            int8: features.f16i8.shader_int8 == vk::TRUE,
            integer_dot: features.dot.shader_integer_dot_product == vk::TRUE,
            subgroup_size_control: features.subgroup.subgroup_size_control == vk::TRUE,
            buffer_device_address: features.f12.buffer_device_address == vk::TRUE,
            timeline_semaphore: features.f12.timeline_semaphore == vk::TRUE,
            storage_buffer_16: features.storage16.storage_buffer16_bit_access == vk::TRUE,
        };
        let has_device_address = info.buffer_device_address;

        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { device.create_command_pool(&pool_ci, None) }
            .map_err(|e| anyhow!("create_command_pool: {e:?}"))?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cbs = unsafe { device.allocate_command_buffers(&alloc) }
            .map_err(|e| anyhow!("allocate_command_buffers: {e:?}"))?;
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| anyhow!("create_fence: {e:?}"))?;
        let submit = std::sync::Mutex::new(SubmitState {
            pool,
            cb: cbs[0],
            fence,
        });
        let spin_fence = std::env::var_os("FLASHMOE_NO_SPIN_FENCE").is_none();
        let no_wave32 = std::env::var_os("FLASHMOE_NO_WAVE32").is_some();

        Ok(Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            queue_family,
            mem_properties,
            info,
            has_device_address,
            has_external_memory_host,
            spin_fence,
            no_wave32,
            submit,
        })
    }

    /// Record, submit and wait for the reusable command buffer.
    ///
    /// Creating a command pool, command buffer and fence per dispatch costs
    /// several kernel ioctls; at ~1000 dispatches per token that dominated the
    /// forward.  One persistent pool/buffer/fence cuts it to submit + wait.
    pub fn submit_one<F>(&self, record: F) -> Result<()>
    where
        F: FnOnce(vk::CommandBuffer) -> Result<()>,
    {
        let state = self.submit.lock().unwrap();
        unsafe {
            let cb = state.cb;
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow!("reset_command_buffer: {e:?}"))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cb, &begin)
                .map_err(|e| anyhow!("begin_command_buffer: {e:?}"))?;

            let mut result = record(cb);
            if let Err(e) = self.device.end_command_buffer(cb) {
                result = Err(anyhow!("end_command_buffer: {e:?}"));
            }

            if result.is_ok() {
                let command_buffers = [cb];
                let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
                if let Err(e) = self.device.queue_submit(self.queue, &[submit], state.fence) {
                    result = Err(anyhow!("queue_submit: {e:?}"));
                } else if self.spin_fence {
                    loop {
                        match self.device.get_fence_status(state.fence) {
                            Ok(true) => break,
                            Ok(false) => std::hint::spin_loop(),
                            Err(e) => { result = Err(anyhow!("get_fence_status: {e:?}")); break; }
                        }
                    }
                } else if let Err(e) =
                    self.device.wait_for_fences(&[state.fence], true, u64::MAX)
                {
                    result = Err(anyhow!("wait_for_fences: {e:?}"));
                }
                // The fence is reusable only after it has been waited on.
                self.device
                    .reset_fences(&[state.fence])
                    .map_err(|e| anyhow!("reset_fences: {e:?}"))?;
            }
            result
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(state) = self.submit.get_mut() {
                self.device.destroy_fence(state.fence, None);
                self.device.destroy_command_pool(state.pool, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn query_features(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Features {
    let core = {
        let mut features = vk::PhysicalDeviceFeatures2::default();
        unsafe { instance.get_physical_device_features2(pd, &mut features) };
        features.features
    };
    let f12 = {
        let mut f = vk::PhysicalDeviceVulkan12Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f
    };
    let f13 = {
        let mut f = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f
    };
    let f16i8 = {
        let mut f = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f
    };
    let dot = {
        let mut f = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f
    };
    let subgroup = {
        let mut f = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f
    };
    let storage16 = {
        let mut f = vk::PhysicalDevice16BitStorageFeatures::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f
    };
    Features {
        core,
        f12,
        f13,
        f16i8,
        dot,
        subgroup,
        storage16,
    }
}

fn query_subgroup(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
) -> vk::PhysicalDeviceSubgroupProperties<'_> {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    unsafe { instance.get_physical_device_properties2(pd, &mut props) };
    subgroup
}

pub fn print_device(ctx: &Context) {
    let info = &ctx.info;
    println!("device:   {}", info.name);
    println!(
        "vendor:   0x{:04x}, device 0x{:04x}",
        info.vendor_id, info.device_id
    );
    println!("type:     {:?}", info.device_type);
    println!(
        "api:      {}.{}.{}",
        vk::api_version_major(info.api_version),
        vk::api_version_minor(info.api_version),
        vk::api_version_patch(info.api_version)
    );
    println!("driver:   0x{:08x}", info.driver_version);
    println!("queue:    family {}", ctx.queue_family);
    println!("subgroup: {}", info.subgroup_size);
    println!(
        "features: float16={}, int8={}, dot4={}, subgroup-control={}, bda={}, timeline={}, 16-bit-storage={}",
        yes_no(info.float16),
        yes_no(info.int8),
        yes_no(info.integer_dot),
        yes_no(info.subgroup_size_control),
        yes_no(info.buffer_device_address),
        yes_no(info.timeline_semaphore),
        yes_no(info.storage_buffer_16),
    );
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryPreference {
    Default,
    HostOnly,
    HostCached,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferSlice {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
}

pub struct Buffer {
    device: Arc<ash::Device>,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pub size: u64,
    mapped: Option<*mut u8>,
    coherent: bool,
}

impl Buffer {
    pub fn new(
        ctx: &Context,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
    ) -> Result<Self> {
        Self::new_with_preference(ctx, size, usage, host_visible, MemoryPreference::Default)
    }

    pub fn new_host_only(
        ctx: &Context,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
    ) -> Result<Self> {
        Self::new_with_preference(ctx, size, usage, host_visible, MemoryPreference::HostOnly)
    }

    pub fn new_host_cached(
        ctx: &Context,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::new_with_preference(ctx, size, usage, true, MemoryPreference::HostCached)
    }

    fn new_with_preference(
        ctx: &Context,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
        preference: MemoryPreference,
    ) -> Result<Self> {
        let device = ctx.device.clone();
        let want_address = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            && ctx.has_device_address;
        let usage = if want_address {
            usage
        } else {
            usage & !vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        };

        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| anyhow!("create_buffer: {e:?}"))?;

        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory_type = select_memory_type(
            &ctx.mem_properties,
            requirements.memory_type_bits,
            host_visible,
            preference,
        )
        .ok_or_else(|| anyhow!("no suitable memory type for a {size} byte buffer"))?;

        let mut address_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);
        if want_address {
            alloc = alloc.push_next(&mut address_flags);
        }

        let memory = unsafe { device.allocate_memory(&alloc, None) }
            .map_err(|e| anyhow!("allocate_memory: {e:?}"))?;
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| anyhow!("bind_buffer_memory: {e:?}"))?;

        let coherent = ctx.mem_properties.memory_types[memory_type as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let mapped = if host_visible {
            let ptr = unsafe {
                device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            }
            .map_err(|e| anyhow!("map_memory: {e:?}"))?;
            Some(ptr as *mut u8)
        } else {
            None
        };

        if want_address {
            let _ = unsafe {
                device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                )
            };
        }

        Ok(Self {
            device,
            buffer,
            memory,
            size,
            mapped,
            coherent,
        })
    }

    /// Import an existing host mapping as a Vulkan storage buffer.
    ///
    /// The caller must keep the mapping alive for the buffer's lifetime. This
    /// is the zero-copy path for GGUF weights on an APU: Vulkan reads the same
    /// page-cache pages that `mmap` already holds, so 18 GiB of weights do not
    /// get duplicated in RAM.
    pub fn import_host(ctx: &Context, host_ptr: *const u8, size: u64) -> Result<Self> {
        if host_ptr.is_null() || size == 0 {
            bail!("cannot import an empty host pointer");
        }
        if !ctx.has_external_memory_host {
            bail!("VK_EXT_external_memory_host is not enabled on this device");
        }

        let device = ctx.device.clone();
        let ext = ash::ext::external_memory_host::Device::new(&ctx.instance, &device);
        let mut host_props = vk::MemoryHostPointerPropertiesEXT::default();
        let result = unsafe {
            (ext.fp().get_memory_host_pointer_properties_ext)(
                device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr.cast(),
                &mut host_props,
            )
        };
        if result != vk::Result::SUCCESS {
            bail!("host pointer is not importable: {result:?}");
        }

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE)
                    .push_next(&mut external),
                None,
            )
        }
        .map_err(|e| anyhow!("create external buffer: {e:?}"))?;

        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let type_bits = requirements.memory_type_bits & host_props.memory_type_bits;
        let memory_type = (0..ctx.mem_properties.memory_type_count)
            .find(|&i| type_bits & (1u32 << i) != 0)
            .ok_or_else(|| anyhow!("no memory type accepts the imported host pointer"))?;

        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(host_ptr.cast_mut().cast());
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type)
            .push_next(&mut import);
        let memory = unsafe { device.allocate_memory(&alloc, None) }
            .map_err(|e| anyhow!("import host memory: {e:?}"))?;
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| anyhow!("bind imported memory: {e:?}"))?;

        Ok(Self {
            device,
            buffer,
            memory,
            size,
            mapped: None,
            coherent: false,
        })
    }

    pub fn write<T: bytemuck::Pod>(&self, data: &[T]) -> Result<()> {
        self.write_at(0, data)
    }

    pub fn write_at<T: bytemuck::Pod>(&self, offset: u64, data: &[T]) -> Result<()> {
        let ptr = self
            .mapped
            .ok_or_else(|| anyhow!("buffer is not host-visible"))?;
        let bytes = bytemuck::cast_slice(data);
        if offset + bytes.len() as u64 > self.size {
            bail!(
                "write of {} bytes at {} into a {} byte buffer",
                bytes.len(),
                offset,
                self.size
            );
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                ptr.add(offset as usize),
                bytes.len(),
            )
        };
        if !self.coherent {
            let ranges = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe { self.device.flush_mapped_memory_ranges(&ranges) }
                .map_err(|e| anyhow!("flush_mapped_memory_ranges: {e:?}"))?;
        }
        Ok(())
    }

    pub fn read<T: bytemuck::Pod>(&self, out: &mut [T]) -> Result<()> {
        self.read_at(0, out)
    }

    pub fn read_at<T: bytemuck::Pod>(&self, offset: u64, out: &mut [T]) -> Result<()> {
        let ptr = self
            .mapped
            .ok_or_else(|| anyhow!("buffer is not host-visible"))?;
        let bytes = bytemuck::cast_slice_mut(out);
        if offset + bytes.len() as u64 > self.size {
            bail!(
                "read of {} bytes at {} from a {} byte buffer",
                bytes.len(),
                offset,
                self.size
            );
        }
        if !self.coherent {
            let ranges = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe { self.device.invalidate_mapped_memory_ranges(&ranges) }
                .map_err(|e| anyhow!("invalidate_mapped_memory_ranges: {e:?}"))?;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                ptr.add(offset as usize),
                bytes.as_mut_ptr(),
                bytes.len(),
            )
        };
        Ok(())
    }
}

/// Helper to record a compute-to-compute memory barrier over buffer slices.
pub(crate) fn cmd_barrier_compute(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    writes: &[BufferSlice],
) {
    if writes.is_empty() {
        return;
    }
    let barriers: Vec<vk::BufferMemoryBarrier<'_>> = writes
        .iter()
        .map(|s| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(s.buffer)
                .offset(s.offset)
                .size(s.size)
        })
        .collect();
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &barriers,
            &[],
        );
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if self.mapped.is_some() {
                self.device.unmap_memory(self.memory);
            }
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

fn select_memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    host_visible: bool,
    preference: MemoryPreference,
) -> Option<u32> {
    const HOST_VISIBLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
    const HOST_COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
    const HOST_CACHED: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;
    const DEVICE_LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

    let candidates: &[vk::MemoryPropertyFlags] = if preference == MemoryPreference::HostCached {
        &[
            HOST_VISIBLE | HOST_COHERENT | HOST_CACHED,
            HOST_VISIBLE | HOST_CACHED,
            HOST_VISIBLE | HOST_COHERENT,
            HOST_VISIBLE,
        ]
    } else if preference == MemoryPreference::HostOnly {
        &[HOST_VISIBLE | HOST_COHERENT, HOST_VISIBLE]
    } else if host_visible {
        &[
            DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT,
            HOST_VISIBLE | HOST_COHERENT,
            HOST_VISIBLE,
        ]
    } else {
        &[DEVICE_LOCAL]
    };

    for &want in candidates {
        for index in 0..memory.memory_type_count {
            let bit = 1u32 << index;
            if type_bits & bit != 0
                && memory.memory_types[index as usize]
                    .property_flags
                    .contains(want)
            {
                return Some(index);
            }
        }
    }
    None
}

pub struct Pipeline {
    device: Arc<ash::Device>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_sets: Vec<vk::DescriptorSet>,
    cursor: std::sync::atomic::AtomicUsize,
    n_buffers: u32,
}

const DESCRIPTOR_RING: usize = 2048;

impl Pipeline {
    pub fn new(
        ctx: &Context,
        code: &[u32],
        n_buffers: u32,
        push_size: u32,
    ) -> Result<Self> {
        Self::new_with_subgroup_size(ctx, code, n_buffers, push_size, None)
    }

    pub fn new_with_subgroup_size(
        ctx: &Context,
        code: &[u32],
        n_buffers: u32,
        push_size: u32,
        req_subgroup_size: Option<u32>,
    ) -> Result<Self> {
        let device = ctx.device.clone();

        let module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(code),
                None,
            )
        }
        .map_err(|e| anyhow!("create_shader_module: {e:?}"))?;

        let bindings: Vec<_> = (0..n_buffers)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| anyhow!("create_descriptor_set_layout: {e:?}"))?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_size);
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&[push_range]),
                None,
            )
        }
        .map_err(|e| anyhow!("create_pipeline_layout: {e:?}"))?;

        let use_req_sub = req_subgroup_size.filter(|_| {
            ctx.info.subgroup_size_control && !ctx.no_wave32
        });
        let mut sub_ci = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(use_req_sub.unwrap_or(32));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if use_req_sub.is_some() {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut sub_ci);
        }
        let pipeline_ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let pipelines = unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_ci], None)
        }
        .map_err(|(_, e)| anyhow!("create_compute_pipelines: {e:?}"))?;
        let pipeline = pipelines[0];
        unsafe { device.destroy_shader_module(module, None) };

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(n_buffers * DESCRIPTOR_RING as u32)];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(DESCRIPTOR_RING as u32),
                None,
            )
        }
        .map_err(|e| anyhow!("create_descriptor_pool: {e:?}"))?;

        let layouts = vec![set_layout; DESCRIPTOR_RING];
        let descriptor_sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| anyhow!("allocate_descriptor_sets: {e:?}"))?;

        Ok(Self {
            device,
            pipeline,
            layout,
            set_layout,
            descriptor_pool,
            descriptor_sets,
            cursor: std::sync::atomic::AtomicUsize::new(0),
            n_buffers,
        })
    }

    pub fn bind(&self, cb: vk::CommandBuffer, buffers: &[vk::Buffer]) {
        assert!(buffers.len() <= 16);
        let mut ranges = [BufferSlice {
            buffer: vk::Buffer::null(),
            offset: 0,
            size: vk::WHOLE_SIZE,
        }; 16];
        for (dst, &buffer) in ranges.iter_mut().zip(buffers.iter()) {
            dst.buffer = buffer;
        }
        self.bind_ranges(cb, &ranges[..buffers.len()]);
    }

    pub fn bind_ranges(&self, cb: vk::CommandBuffer, ranges: &[BufferSlice]) {
        let set = self.prepare_ranges(ranges);
        self.bind_prepared(cb, set);
    }

    /// Update a descriptor set from the ring without recording anything.
    /// Batches must prepare every set before beginning the command buffer:
    /// updating a set that is already bound to a recording command buffer is
    /// not allowed and made RADV crash.
    pub fn prepare_ranges(&self, ranges: &[BufferSlice]) -> vk::DescriptorSet {
        assert_eq!(ranges.len(), self.n_buffers as usize);
        assert!(ranges.len() <= 16);
        let index = self
            .cursor
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % DESCRIPTOR_RING;
        let set = self.descriptor_sets[index];
        write_storage_descriptor_set(&self.device, set, ranges);
        set
    }

    pub fn bind_prepared(&self, cb: vk::CommandBuffer, set: vk::DescriptorSet) {
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

fn write_storage_descriptor_set(
    device: &ash::Device,
    set: vk::DescriptorSet,
    ranges: &[BufferSlice],
) {
    assert!(ranges.len() <= 16);
    let mut infos = [vk::DescriptorBufferInfo::default(); 16];
    for (dst, slice) in infos.iter_mut().zip(ranges.iter()) {
        *dst = vk::DescriptorBufferInfo::default()
            .buffer(slice.buffer)
            .offset(slice.offset)
            .range(slice.size);
    }
    let mut writes = [vk::WriteDescriptorSet::default(); 16];
    for (binding, (dst, info)) in writes.iter_mut().zip(infos[..ranges.len()].iter()).enumerate() {
        *dst = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding as u32)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(info));
    }
    unsafe { device.update_descriptor_sets(&writes[..ranges.len()], &[]) };
}

pub struct PersistentDescriptorPool {
    device: Arc<ash::Device>,
    pool: vk::DescriptorPool,
}

impl PersistentDescriptorPool {
    pub fn new(ctx: &Context, max_sets: u32, max_descriptors: u32) -> Result<Self> {
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(max_descriptors)];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&pool_sizes)
                    .max_sets(max_sets),
                None,
            )
        }
        .map_err(|e| anyhow!("create_descriptor_pool: {e:?}"))?;
        Ok(Self {
            device: ctx.device.clone(),
            pool,
        })
    }

    pub fn alloc(&self, pipeline: &Pipeline, ranges: &[BufferSlice]) -> Result<vk::DescriptorSet> {
        assert_eq!(ranges.len(), pipeline.n_buffers as usize);
        let layouts = [pipeline.set_layout];
        let sets = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| anyhow!("allocate_descriptor_sets: {e:?}"))?;
        let set = sets[0];
        write_storage_descriptor_set(&self.device, set, ranges);
        Ok(set)
    }
}

impl Drop for PersistentDescriptorPool {
    fn drop(&mut self) {
        unsafe { self.device.destroy_descriptor_pool(self.pool, None) };
    }
}

pub fn selftest() -> Result<()> {
    let ctx = Context::new()?;
    print_device(&ctx);

    const N: u32 = 4096;
    let mut input = vec![0.0f32; N as usize];
    for (index, value) in input.iter_mut().enumerate() {
        *value = index as f32 * 0.5;
    }

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let input_buffer = Buffer::new(&ctx, N as u64 * 4, usage, true)?;
    let output_buffer = Buffer::new(&ctx, N as u64 * 4, usage, true)?;
    input_buffer.write(&input)?;

    let spv: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders/selftest.comp.spv"));
    let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
    let pipeline = Pipeline::new(&ctx, &code, 2, 12)?;

    let started = std::time::Instant::now();
    ctx.submit_one(|cb| {
        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct PushConstants {
            n: u32,
            a: f32,
            b: f32,
        }

        unsafe {
            ctx.device.cmd_bind_pipeline(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline,
            );
            pipeline.bind(cb, &[input_buffer.buffer, output_buffer.buffer]);
            let push = PushConstants {
                n: N,
                a: 2.0,
                b: 1.0,
            };
            ctx.device.cmd_push_constants(
                cb,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_dispatch(cb, N.div_ceil(256), 1, 1);

            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(output_buffer.buffer)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            ctx.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
        Ok(())
    })?;
    let elapsed = started.elapsed();

    let mut output = vec![0.0f32; N as usize];
    output_buffer.read(&mut output)?;

    let mut max_error = 0.0f32;
    for (index, &actual) in output.iter().enumerate() {
        let expected = 2.0 * input[index] + 1.0;
        max_error = max_error.max((actual - expected).abs());
    }

    println!(
        "selftest: {N} elements, max error {max_error:.3e}, dispatch+fence {:.2} ms",
        elapsed.as_secs_f64() * 1e3
    );
    if max_error > 1e-4 {
        bail!("selftest failed: max error {max_error}");
    }
    println!("selftest: OK");
    Ok(())
}
