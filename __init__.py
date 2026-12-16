try:
    # Normal path when ComfyUI loads this as a proper package.
    from .modules.any_llm_text_node import SupersideAnyLLMTextNode
    from .modules.any_llm_vision_node import SupersideAnyLLMVisionNode
    from .modules.bria_background_replace_node import SupersideBriaBackgroundReplaceNode
    from .modules.bria_background_standardizer_node import SupersideBriaBackgroundStandardizerNode
    from .modules.bria_replace_background_node import SupersideBriaReplaceBackgroundNode
    from .modules.color_grading_node import SupersideColorGradingNode
    from .modules.color_match_node import SupersideColorMatchNode
    from .modules.crop_by_region_node import SupersideCropByRegionNode
    from .modules.crop_to_size_node import SupersideCropToSizeNode
    from .modules.crystal_upscaler_node import SupersideCrystalUpscalerNode
    from .modules.stitch_region_node import SupersideStitchRegionNode
    from .modules.skin_intensity_prompt_node import SupersideSkinIntensityPromptNode
    from .modules.fal_cost_report_node import SupersideFalCostReportNode
    from .modules.florence_2_caption_node import SupersideFlorence2CaptionNode
    from .modules.florence_2_region_selector_node import SupersideFlorence2RegionSelectorNode
    from .modules.flux_kontext_max_multi_node import SupersideFluxKontextMaxMultiImageNode
    from .modules.flux_pro_fill_node import SupersideFluxProFillNode
    from .modules.gemini_omni_flash_edit_node import SupersideGeminiOmniFlashEditNode
    from .modules.gpt_image_2_edit_node import SupersideGPTImage2EditNode
    from .modules.gpt_image_25_sunburst_edit_node import SupersideGPTImage25SunburstEditNode
    from .modules.gpt_image_26_sunburst_edit_node import SupersideGPTImage26SunburstEditNode
    from .modules.grok_imagine_image_quality_edit_node import SupersideGrokImagineImageQualityEditNode
    from .modules.grok_imagine_image_v2_edit_node import SupersideGrokImagineImageV2EditNode
    from .modules.ideogram_upscale_node import SupersideIdeogramUpscaleNode
    from .modules.ideogram_v45_edit_node import SupersideIdeogramV45EditNode
    from .modules.image_retouch_node import SupersideImageRetouchNode
    from .modules.juggernaut_flux_pro_img2img_node import SupersideJuggernautFluxProImg2ImgNode
    from .modules.kling_21_image_to_video_node import SupersideKling21ImageToVideoNode
    from .modules.kling_25_turbo_pro_image_to_video_node import SupersideKling25TurboProImageToVideoNode
    from .modules.manual_detail_sheet_node import SupersideManualDetailSheetNode
    from .modules.nano_banana_pro_node import SupersideNanoBananaProEditNode
    from .modules.nano_banana_v2_edit_node import SupersideNanoBananaV2EditNode
    from .modules.nano_banana_v21_edit_node import SupersideNanoBananaV21EditNode
    from .modules.nano_banana_v3_edit_node import SupersideNanoBananaV3EditNode
    from .modules.normalize_product_node import SupersideNormalizeProductNode
    from .modules.sku_reference_sheet_node import SupersideSkuReferenceSheetNode
    from .modules.product_research_node import SupersideProductResearchNode
    from .modules.product_sheet_node import SupersideProductSheetNode
    from .modules.product_sheet_auto_node import SupersideProductSheetAutoNode
    from .modules.product_video_reference_node import SupersideProductVideoReferenceNode
    from .modules import folder_picker as _folder_picker
    from .modules.pasd_upscaler_node import SupersidePASDUpscalerNode
    from .modules.prompt_box_node import SupersidePromptBoxNode
    from .modules.prompt_splitter_node import SupersidePromptSplitterNode
    from .modules.reverse_video_node import SupersideReverseVideoNode
    from .modules.resize_long_side_node import SupersideResizeLongSideNode
    from .modules.resize_to_match_node import SupersideResizeToMatchNode
    from .modules.sam_3_region_selector_node import SupersideSAM3RegionSelectorNode
    from .modules.seedance_lite_image_to_video_node import SupersideSeedanceLiteImageToVideoNode
    from .modules.seedance_pro_image_to_video_node import SupersideSeedanceProImageToVideoNode
    from .modules.seedream_v45_edit_node import SupersideSeedreamV45EditNode
    from .modules.seedream_v5_pro_edit_node import SupersideSeedreamV5ProEditNode
    from .modules.seedvr_2_upscale_image_node import SupersideSeedVR2UpscaleImageNode
    from .modules.seedvr_upscale_video_node import SupersideSeedVRUpscaleVideoNode
    from .modules.smart_detail_sheet_node import SupersideSmartDetailSheetNode
    from .modules.topaz_upscale_image_node import SupersideTopazUpscaleImageNode
    from .modules.wan_25_image_to_image_node import SupersideWan25ImageToImageNode
    from .modules.wan_25_image_to_video_node import SupersideWan25ImageToVideoNode
    from .modules.white_balance_node import SupersideWhiteBalanceNode
    from .modules.z_image_inpaint_lora_node import SupersideZImageInpaintLoraNode
    from .modules.skin_detail_z_image_lora_node import SupersideSkinDetailZImageLoraNode
    from .modules.z_image_lora_trainer_node import SupersideZImageLoraTrainerNode
    from .modules.load_image_node import SupersideLoadImageNode
    from .modules.save_image_node import SupersideSaveImageNode, SupersidePreviewImageNode
    from .modules.image_scale_to_total_pixels_node import SupersideImageScaleToTotalPixelsNode
    from .modules.image_composite_masked_node import SupersideImageCompositeMaskedNode
    from .modules.mask_to_image_node import SupersideMaskToImageNode, SupersideMaskPreviewNode
    from .modules.grow_mask_with_blur_node import SupersideGrowMaskWithBlurNode
    from .modules.cut_by_mask_node import SupersideCutByMaskNode
    from .modules.combine_prompt_node import SupersideCombinePromptNode
    from .modules.prompt_variants_node import (
        SupersidePromptSlotsNode,
        SupersidePromptVariantsNode,
    )
    from .modules.image_compare_node import SupersideImageCompareNode, SupersideImageComparerNode
    from .modules.load_images_from_folder_node import SupersideLoadImagesFromFolderNode
    from .modules.text_preview_node import SupersideTextPreviewNode
    from .modules.portrait_sections_node import SupersidePortraitSectionsNode
    from .modules.scene_exclusion_mask_node import SupersideSceneExclusionMaskNode
    from .modules.scene_realism_prompt_node import SupersideSceneRealismPromptNode
    from .modules.architectural_style_prompt_node import SupersideArchitecturalStylePromptNode

except ImportError:
    # Fallback for environments where this hyphenated folder name doesn't get
    # a normal package import context (e.g. running files directly).
    import os
    import sys

    _this_dir = os.path.dirname(os.path.abspath(__file__))
    if _this_dir not in sys.path:
        sys.path.insert(0, _this_dir)

    from modules.any_llm_text_node import SupersideAnyLLMTextNode
    from modules.any_llm_vision_node import SupersideAnyLLMVisionNode
    from modules.bria_background_replace_node import SupersideBriaBackgroundReplaceNode
    from modules.bria_background_standardizer_node import SupersideBriaBackgroundStandardizerNode
    from modules.bria_replace_background_node import SupersideBriaReplaceBackgroundNode
    from modules.color_grading_node import SupersideColorGradingNode
    from modules.color_match_node import SupersideColorMatchNode
    from modules.crop_by_region_node import SupersideCropByRegionNode
    from modules.crop_to_size_node import SupersideCropToSizeNode
    from modules.crystal_upscaler_node import SupersideCrystalUpscalerNode
    from modules.stitch_region_node import SupersideStitchRegionNode
    from modules.skin_intensity_prompt_node import SupersideSkinIntensityPromptNode
    from modules.fal_cost_report_node import SupersideFalCostReportNode
    from modules.florence_2_caption_node import SupersideFlorence2CaptionNode
    from modules.florence_2_region_selector_node import SupersideFlorence2RegionSelectorNode
    from modules.flux_kontext_max_multi_node import SupersideFluxKontextMaxMultiImageNode
    from modules.flux_pro_fill_node import SupersideFluxProFillNode
    from modules.gemini_omni_flash_edit_node import SupersideGeminiOmniFlashEditNode
    from modules.gpt_image_2_edit_node import SupersideGPTImage2EditNode
    from modules.gpt_image_25_sunburst_edit_node import SupersideGPTImage25SunburstEditNode
    from modules.gpt_image_26_sunburst_edit_node import SupersideGPTImage26SunburstEditNode
    from modules.grok_imagine_image_quality_edit_node import SupersideGrokImagineImageQualityEditNode
    from modules.grok_imagine_image_v2_edit_node import SupersideGrokImagineImageV2EditNode
    from modules.ideogram_upscale_node import SupersideIdeogramUpscaleNode
    from modules.ideogram_v45_edit_node import SupersideIdeogramV45EditNode
    from modules.image_retouch_node import SupersideImageRetouchNode
    from modules.juggernaut_flux_pro_img2img_node import SupersideJuggernautFluxProImg2ImgNode
    from modules.kling_21_image_to_video_node import SupersideKling21ImageToVideoNode
    from modules.kling_25_turbo_pro_image_to_video_node import SupersideKling25TurboProImageToVideoNode
    from modules.manual_detail_sheet_node import SupersideManualDetailSheetNode
    from modules.nano_banana_pro_node import SupersideNanoBananaProEditNode
    from modules.nano_banana_v2_edit_node import SupersideNanoBananaV2EditNode
    from modules.nano_banana_v21_edit_node import SupersideNanoBananaV21EditNode
    from modules.nano_banana_v3_edit_node import SupersideNanoBananaV3EditNode
    from modules.normalize_product_node import SupersideNormalizeProductNode
    from modules.sku_reference_sheet_node import SupersideSkuReferenceSheetNode
    from modules.product_research_node import SupersideProductResearchNode
    from modules.product_sheet_node import SupersideProductSheetNode
    from modules.product_sheet_auto_node import SupersideProductSheetAutoNode
    from modules.product_video_reference_node import SupersideProductVideoReferenceNode
    from modules import folder_picker as _folder_picker
    from modules.pasd_upscaler_node import SupersidePASDUpscalerNode
    from modules.prompt_box_node import SupersidePromptBoxNode
    from modules.prompt_splitter_node import SupersidePromptSplitterNode
    from modules.reverse_video_node import SupersideReverseVideoNode
    from modules.resize_long_side_node import SupersideResizeLongSideNode
    from modules.resize_to_match_node import SupersideResizeToMatchNode
    from modules.sam_3_region_selector_node import SupersideSAM3RegionSelectorNode
    from modules.seedance_lite_image_to_video_node import SupersideSeedanceLiteImageToVideoNode
    from modules.seedance_pro_image_to_video_node import SupersideSeedanceProImageToVideoNode
    from modules.seedream_v45_edit_node import SupersideSeedreamV45EditNode
    from modules.seedream_v5_pro_edit_node import SupersideSeedreamV5ProEditNode
    from modules.seedvr_2_upscale_image_node import SupersideSeedVR2UpscaleImageNode
    from modules.seedvr_upscale_video_node import SupersideSeedVRUpscaleVideoNode
    from modules.smart_detail_sheet_node import SupersideSmartDetailSheetNode
    from modules.topaz_upscale_image_node import SupersideTopazUpscaleImageNode
    from modules.wan_25_image_to_image_node import SupersideWan25ImageToImageNode
    from modules.wan_25_image_to_video_node import SupersideWan25ImageToVideoNode
    from modules.white_balance_node import SupersideWhiteBalanceNode
    from modules.z_image_inpaint_lora_node import SupersideZImageInpaintLoraNode
    from modules.skin_detail_z_image_lora_node import SupersideSkinDetailZImageLoraNode
    from modules.z_image_lora_trainer_node import SupersideZImageLoraTrainerNode
    from modules.load_image_node import SupersideLoadImageNode
    from modules.save_image_node import SupersideSaveImageNode, SupersidePreviewImageNode
    from modules.image_scale_to_total_pixels_node import SupersideImageScaleToTotalPixelsNode
    from modules.image_composite_masked_node import SupersideImageCompositeMaskedNode
    from modules.mask_to_image_node import SupersideMaskToImageNode, SupersideMaskPreviewNode
    from modules.grow_mask_with_blur_node import SupersideGrowMaskWithBlurNode
    from modules.cut_by_mask_node import SupersideCutByMaskNode
    from modules.combine_prompt_node import SupersideCombinePromptNode
    from modules.prompt_variants_node import (
        SupersidePromptSlotsNode,
        SupersidePromptVariantsNode,
    )
    from modules.image_compare_node import SupersideImageCompareNode, SupersideImageComparerNode
    from modules.load_images_from_folder_node import SupersideLoadImagesFromFolderNode
    from modules.text_preview_node import SupersideTextPreviewNode
    from modules.portrait_sections_node import SupersidePortraitSectionsNode
    from modules.scene_exclusion_mask_node import SupersideSceneExclusionMaskNode
    from modules.scene_realism_prompt_node import SupersideSceneRealismPromptNode
    from modules.architectural_style_prompt_node import SupersideArchitecturalStylePromptNode

NODE_CLASS_MAPPINGS = {
    "SupersideAnyLLMTextNode": SupersideAnyLLMTextNode,
    "SupersideAnyLLMVisionNode": SupersideAnyLLMVisionNode,
    "SupersideBriaBackgroundReplaceNode": SupersideBriaBackgroundReplaceNode,
    "SupersideBriaBackgroundStandardizerNode": SupersideBriaBackgroundStandardizerNode,
    "SupersideBriaReplaceBackgroundNode": SupersideBriaReplaceBackgroundNode,
    "SupersideColorGradingNode": SupersideColorGradingNode,
    "SupersideColorMatchNode": SupersideColorMatchNode,
    "SupersideCropByRegionNode": SupersideCropByRegionNode,
    "SupersideCropToSizeNode": SupersideCropToSizeNode,
    "SupersideCrystalUpscalerNode": SupersideCrystalUpscalerNode,
    "SupersideStitchRegionNode": SupersideStitchRegionNode,
    "SupersideSkinIntensityPromptNode": SupersideSkinIntensityPromptNode,
    "SupersideFalCostReportNode": SupersideFalCostReportNode,
    "SupersideFlorence2CaptionNode": SupersideFlorence2CaptionNode,
    "SupersideFlorence2RegionSelectorNode": SupersideFlorence2RegionSelectorNode,
    "SupersideFluxKontextMaxMultiImageNode": SupersideFluxKontextMaxMultiImageNode,
    "SupersideFluxProFillNode": SupersideFluxProFillNode,
    "SupersideGeminiOmniFlashEditNode": SupersideGeminiOmniFlashEditNode,
    "SupersideGPTImage2EditNode": SupersideGPTImage2EditNode,
    "SupersideGPTImage25SunburstEditNode": SupersideGPTImage25SunburstEditNode,
    "SupersideGPTImage26SunburstEditNode": SupersideGPTImage26SunburstEditNode,
    "SupersideGrokImagineImageQualityEditNode": SupersideGrokImagineImageQualityEditNode,
    "SupersideGrokImagineImageV2EditNode": SupersideGrokImagineImageV2EditNode,
    "SupersideIdeogramUpscaleNode": SupersideIdeogramUpscaleNode,
    "SupersideIdeogramV45EditNode": SupersideIdeogramV45EditNode,
    "SupersideImageRetouchNode": SupersideImageRetouchNode,
    "SupersideJuggernautFluxProImg2ImgNode": SupersideJuggernautFluxProImg2ImgNode,
    "SupersideKling21ImageToVideoNode": SupersideKling21ImageToVideoNode,
    "SupersideKling25TurboProImageToVideoNode": SupersideKling25TurboProImageToVideoNode,
    "SupersideManualDetailSheetNode": SupersideManualDetailSheetNode,
    "SupersideNanoBananaProEditNode": SupersideNanoBananaProEditNode,
    "SupersideNanoBananaV2EditNode": SupersideNanoBananaV2EditNode,
    "SupersideNanoBananaV21EditNode": SupersideNanoBananaV21EditNode,
    "SupersideNanoBananaV3EditNode": SupersideNanoBananaV3EditNode,
    "SupersideNormalizeProductNode": SupersideNormalizeProductNode,
    "SupersideSkuReferenceSheetNode": SupersideSkuReferenceSheetNode,
    "SupersideProductResearchNode": SupersideProductResearchNode,
    "SupersideProductSheetNode": SupersideProductSheetNode,
    "SupersideProductSheetAutoNode": SupersideProductSheetAutoNode,
    "SupersideProductVideoReferenceNode": SupersideProductVideoReferenceNode,
    "SupersidePASDUpscalerNode": SupersidePASDUpscalerNode,
    "SupersidePromptBoxNode": SupersidePromptBoxNode,
    "SupersidePromptSplitterNode": SupersidePromptSplitterNode,
    "SupersideResizeLongSideNode": SupersideResizeLongSideNode,
    "SupersideReverseVideoNode": SupersideReverseVideoNode,
    "SupersideResizeToMatchNode": SupersideResizeToMatchNode,
    "SupersideSAM3RegionSelectorNode": SupersideSAM3RegionSelectorNode,
    "SupersideSeedanceLiteImageToVideoNode": SupersideSeedanceLiteImageToVideoNode,
    "SupersideSeedanceProImageToVideoNode": SupersideSeedanceProImageToVideoNode,
    "SupersideSeedreamV45EditNode": SupersideSeedreamV45EditNode,
    "SupersideSeedreamV5ProEditNode": SupersideSeedreamV5ProEditNode,
    "SupersideSeedVR2UpscaleImageNode": SupersideSeedVR2UpscaleImageNode,
    "SupersideSeedVRUpscaleVideoNode": SupersideSeedVRUpscaleVideoNode,
    "SupersideSmartDetailSheetNode": SupersideSmartDetailSheetNode,
    "SupersideTopazUpscaleImageNode": SupersideTopazUpscaleImageNode,
    "SupersideWan25ImageToImageNode": SupersideWan25ImageToImageNode,
    "SupersideWan25ImageToVideoNode": SupersideWan25ImageToVideoNode,
    "SupersideWhiteBalanceNode": SupersideWhiteBalanceNode,
    "SupersideZImageInpaintLoraNode": SupersideZImageInpaintLoraNode,
    "SupersideSkinDetailZImageLoraNode": SupersideSkinDetailZImageLoraNode,
    "SupersideZImageLoraTrainerNode": SupersideZImageLoraTrainerNode,
    "SupersideLoadImageNode": SupersideLoadImageNode,
    "SupersideSaveImageNode": SupersideSaveImageNode,
    "SupersidePreviewImageNode": SupersidePreviewImageNode,
    "SupersideImageScaleToTotalPixelsNode": SupersideImageScaleToTotalPixelsNode,
    "SupersideImageCompositeMaskedNode": SupersideImageCompositeMaskedNode,
    "SupersideMaskToImageNode": SupersideMaskToImageNode,
    "SupersideMaskPreviewNode": SupersideMaskPreviewNode,
    "SupersideGrowMaskWithBlurNode": SupersideGrowMaskWithBlurNode,
    "SupersideCutByMaskNode": SupersideCutByMaskNode,
    "SupersideCombinePromptNode": SupersideCombinePromptNode,
    "SupersidePromptVariantsNode": SupersidePromptVariantsNode,
    "SupersidePromptSlotsNode": SupersidePromptSlotsNode,
    "SupersideImageCompareNode": SupersideImageCompareNode,
    "SupersideImageComparerNode": SupersideImageComparerNode,
    "SupersideLoadImagesFromFolderNode": SupersideLoadImagesFromFolderNode,
    "SupersideTextPreviewNode": SupersideTextPreviewNode,
    "SupersidePortraitSectionsNode": SupersidePortraitSectionsNode,
    "SupersideSceneExclusionMaskNode": SupersideSceneExclusionMaskNode,
    "SupersideSceneRealismPromptNode": SupersideSceneRealismPromptNode,
    "SupersideArchitecturalStylePromptNode": SupersideArchitecturalStylePromptNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SupersideAnyLLMTextNode": "Superside Any LLM Text",
    "SupersideAnyLLMVisionNode": "Superside Any LLM Vision",
    "SupersideBriaBackgroundReplaceNode": "Superside Bria Background Replace",
    "SupersideBriaBackgroundStandardizerNode": "Superside Bria Background Standardizer (Hex Color)",
    "SupersideBriaReplaceBackgroundNode": "Superside Bria Replace Background V2",
    "SupersideColorGradingNode": "Superside Color Grading",
    "SupersideColorMatchNode": "Superside Color Match",
    "SupersideCropByRegionNode": "Superside Crop By Region",
    "SupersideCropToSizeNode": "Superside Crop to Size (anchored)",
    "SupersideCrystalUpscalerNode": "Superside Crystal Upscaler (portrait detail)",
    "SupersideStitchRegionNode": "Superside Stitch Region",
    "SupersideSkinIntensityPromptNode": "Superside Skin Intensity Dial",
    "SupersideFalCostReportNode": "Superside Fal Cost Report",
    "SupersideFlorence2CaptionNode": "Superside Florence-2 Detailed Caption",
    "SupersideFlorence2RegionSelectorNode": "Superside Florence-2 Smart Region Selector",
    "SupersideFluxKontextMaxMultiImageNode": "Superside Flux Kontext Max Multi-Image Node",
    "SupersideFluxProFillNode": "Superside FLUX.1 Pro Fill (dedicated inpaint)",
    "SupersideGeminiOmniFlashEditNode": "Superside Gemini Omni Flash Edit",
    "SupersideGPTImage2EditNode": "Superside GPT Image 2 Edit",
    "SupersideGPTImage25SunburstEditNode": "Superside GPT Image 2.5 Sunburst Edit",
    "SupersideGPTImage26SunburstEditNode": "Superside GPT Image 2.6 Sunburst Edit",
    "SupersideGrokImagineImageQualityEditNode": "Superside Grok Imagine Image Quality Edit",
    "SupersideGrokImagineImageV2EditNode": "Superside Grok Imagine Image v2 Edit",
    "SupersideIdeogramUpscaleNode": "Superside Ideogram Upscale",
    "SupersideIdeogramV45EditNode": "Superside Ideogram V4.5 Edit",
    "SupersideImageRetouchNode": "Superside Image Retouch",
    "SupersideJuggernautFluxProImg2ImgNode": "Superside Juggernaut Flux Pro Image-to-Image",
    "SupersideKling21ImageToVideoNode": "Superside Kling 2.1 Image-to-Video",
    "SupersideKling25TurboProImageToVideoNode": "Superside Kling 2.5 Turbo Pro Image-to-Video",
    "SupersideManualDetailSheetNode": "Superside Manual Detail Sheet",
    "SupersideNanoBananaProEditNode": "Superside Nano Banana Pro Edit Node",
    "SupersideNanoBananaV2EditNode": "Superside Nano Banana V2 Edit Node",
    "SupersideNanoBananaV21EditNode": "Superside Nano Banana 2.1 Edit",
    "SupersideNanoBananaV3EditNode": "Superside Nano Banana 3 Edit",
    "SupersideNormalizeProductNode": "Superside Normalize Product",
    "SupersideSkuReferenceSheetNode": "Superside SKU Reference Sheet",
    "SupersideProductResearchNode": "Superside Product Research",
    "SupersideProductSheetNode": "Superside Product Sheet",
    "SupersideProductSheetAutoNode": "Superside Product Sheet (one step)",
    "SupersideProductVideoReferenceNode": "Superside Product Video Reference",
    "SupersidePASDUpscalerNode": "Superside PASD Upscaler Node",
    "SupersidePromptBoxNode": "Superside Prompt Box",
    "SupersidePromptSplitterNode": "Superside Prompt Splitter",
    "SupersideResizeLongSideNode": "Superside Resize (Long Side)",
    "SupersideReverseVideoNode": "Superside Reverse Video",
    "SupersideResizeToMatchNode": "Superside Resize To Match",
    "SupersideSAM3RegionSelectorNode": "Superside SAM 3 Smart Region Selector",
    "SupersideSeedanceLiteImageToVideoNode": "Superside Seedance Lite Image-to-Video",
    "SupersideSeedanceProImageToVideoNode": "Superside Seedance Pro Image-to-Video",
    "SupersideSeedreamV45EditNode": "Superside Seedream V4.5 Edit",
    "SupersideSeedreamV5ProEditNode": "Superside Seedream V5 Pro Edit",
    "SupersideSeedVR2UpscaleImageNode": "Superside SeedVR2 Upscale Image",
    "SupersideSeedVRUpscaleVideoNode": "Superside SeedVR Upscale Video",
    "SupersideSmartDetailSheetNode": "Superside Smart Detail Sheet",
    "SupersideTopazUpscaleImageNode": "Superside Topaz Upscale Image",
    "SupersideWan25ImageToImageNode": "Superside Wan 2.5 Image-to-Image",
    "SupersideWan25ImageToVideoNode": "Superside Wan 2.5 Image-to-Video",
    "SupersideWhiteBalanceNode": "Superside White Balance",
    "SupersideZImageInpaintLoraNode": "Superside Z-Image Turbo Inpaint+LoRA",
    "SupersideSkinDetailZImageLoraNode": "Superside Z-Image Skin-Detail Inpaint (fixed LoRA)",
    "SupersideZImageLoraTrainerNode": "Superside Z-Image LoRA Trainer",
    "SupersideLoadImageNode": "Superside Load Image",
    "SupersideSaveImageNode": "Superside Save Image",
    "SupersidePreviewImageNode": "Superside Preview Image",
    "SupersideImageScaleToTotalPixelsNode": "Superside Scale Image to Total Pixels",
    "SupersideImageCompositeMaskedNode": "Superside Image Composite Masked",
    "SupersideMaskToImageNode": "Superside Mask To Image",
    "SupersideMaskPreviewNode": "Superside Mask Preview",
    "SupersideGrowMaskWithBlurNode": "Superside Grow Mask With Blur",
    "SupersideCutByMaskNode": "Superside Cut By Mask",
    "SupersideCombinePromptNode": "Superside Combine Prompt",
    "SupersidePromptVariantsNode": "Superside Prompt Variants",
    "SupersidePromptSlotsNode": "Superside Prompt Slots",
    "SupersideImageCompareNode": "Superside Image Compare",
    "SupersideImageComparerNode": "Superside Image Comparer",
    "SupersideLoadImagesFromFolderNode": "Superside Load Images From Folder",
    "SupersideTextPreviewNode": "Superside Text Preview",
    "SupersidePortraitSectionsNode": "Superside Portrait Sections",
    "SupersideSceneExclusionMaskNode": "Superside Scene Exclusion Mask (generic)",
    "SupersideSceneRealismPromptNode": "Superside Scene Realism Dial",
    "SupersideArchitecturalStylePromptNode": "Superside Architectural Style Dial",
}

# The fal video models (Wan 3.0, Kling 3 and 4, Seedance 2.5, the MiniMax H3
# family and the Video 01 Director) are built from a generated field table
# instead of one near-identical file per node - see modules/video_gen_base.py.
# Registering them here, above the pricing pass, means they pick up their price
# notes like every other node.
try:
    try:
        from .modules.video_gen_base import build_all as _build_video_nodes
    except ImportError:
        from modules.video_gen_base import build_all as _build_video_nodes

    _video_classes, _video_display = _build_video_nodes()
    NODE_CLASS_MAPPINGS.update(_video_classes)
    NODE_DISPLAY_NAME_MAPPINGS.update(_video_display)
except Exception as _exc:
    print("[comfyui-superside-nodes] the fal video nodes failed to load, so "
          "none of them will appear: %s" % _exc)


# Show each node's fal.ai price on the node itself. ComfyUI renders DESCRIPTION
# as the node's tooltip, so appending the price there puts it one hover away
# without touching every node file. Nodes that make no fal call are untouched.
try:
    try:
        from .modules import fal_pricing
    except ImportError:
        from modules import fal_pricing

    for _class_name, _cls in NODE_CLASS_MAPPINGS.items():
        _note = fal_pricing.price_note_for_node(_class_name)
        if not _note:
            continue
        _existing = (getattr(_cls, "DESCRIPTION", "") or "").rstrip()
        if "fal price" in _existing:
            continue
        _cls.DESCRIPTION = (_existing + "\n\n" + _note).strip()
except Exception as _exc:  # never block node loading over a tooltip
    print(f"[comfyui-superside-nodes] could not attach price notes: {_exc}")


WEB_DIRECTORY = "web"
_folder_picker.register_routes()      # the "Browse folder..." button of the product nodes

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
